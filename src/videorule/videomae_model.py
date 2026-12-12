"""Fresh joint hierarchical reader with separately supervised CBD and V/F paths.

CBD is a learned label decision, not a confidence threshold. The classifier
returns normalized log probabilities in the fixed order violated/followed/CBD.
The training entrypoint owns the loss weights and data protocol.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SpatialUtilities:
    @staticmethod
    def _check_inputs(spatial, rule, times_s, duration_s, valid, coverage):
        if spatial.ndim != 5 or spatial.shape[1] != 2 or spatial.shape[3:] != (49, 768):
            raise ValueError("Expected spatial [B,2,T,49,768] from layers8/12")
        b, _, t, _, _ = spatial.shape
        if (
            b < 1
            or t < 2
            or rule.shape != (b, 384)
            or times_s.shape != (b, t)
            or duration_s.shape != (b,)
            or valid.shape != (b, t)
            or coverage.shape != (b, t, 49)
        ):
            raise ValueError("Spatial/rule/time/coverage shape mismatch")
        if valid.dtype != torch.bool or (valid.sum(1) < 2).any():
            raise ValueError("At least two valid temporal positions are required")
        if (
            not torch.isfinite(rule).all()
            or not torch.isfinite(times_s).all()
            or not torch.isfinite(duration_s).all()
            or (duration_s <= 0).any()
            or not torch.isfinite(coverage).all()
            or (coverage < 0).any()
            or (coverage > 1).any()
        ):
            raise ValueError("Invalid rule, timestamp, duration or coverage values")
        if (((times_s < 0) | (times_s > duration_s[:, None])) & valid).any():
            raise ValueError("Valid timestamps must lie within video duration")
        if ((coverage.sum(-1) <= 0) & valid).any():
            raise ValueError("Every valid temporal position needs image content")

    @staticmethod
    def temporal_statistics(values, relative_time, valid):
        """Mean/std/max and a signed real-time moment, all with valid masks."""
        w = valid.to(values.dtype).unsqueeze(-1)
        count = w.sum(1).clamp_min(1)
        mean = (values * w).sum(1) / count
        centered = values - mean[:, None]
        variance = (centered.square() * w).sum(1) / count
        std = variance.clamp_min(1e-8).sqrt()
        maximum = values.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(1)
        time_mean = (relative_time * valid).sum(1) / valid.sum(1)
        time_weight = (relative_time - time_mean[:, None]) * valid
        denominator = time_weight.abs().sum(1, keepdim=True)
        moment = (centered * time_weight[:, :, None]).sum(1) / denominator.clamp_min(
            1e-8
        )
        return torch.cat((mean, std, maximum, moment), -1)


class HierarchicalSpatialRuleHead(nn.Module):
    """Two rule-conditioned evidence queries and two binary decision branches."""

    def __init__(self, width=64, dropout=0.4, variant="v3"):
        super().__init__()
        if variant != "v3" or not isinstance(width, int) or width < 2 or width % 2:
            raise ValueError("v3 requires a positive even width")
        if not 0 <= dropout < 1:
            raise ValueError("Invalid dropout")
        self.width, self.variant = width, variant
        self.rule = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, width), nn.GELU())
        self.keys = nn.ModuleList([nn.Linear(768, width) for _ in range(2)])
        # Branch index 0 asks for CBD evidence; index 1 for V/F evidence.
        self.queries = nn.Parameter(torch.randn(2, 2, width) * 0.02)
        self.descriptors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(4 * 768),
                    nn.Linear(4 * 768, width // 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in range(2)
            ]
        )
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width * 3),
                    nn.Linear(width * 3, width),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(width, 1),
                )
                for _ in range(2)
            ]
        )

    @staticmethod
    def compose_log_probabilities(cbd_logit, violation_logit):
        """p(CBD)=sigmoid(c); V/F divide the remaining decidable mass."""
        decidable = F.logsigmoid(-cbd_logit)
        return torch.stack(
            (
                decidable + F.logsigmoid(violation_logit),
                decidable + F.logsigmoid(-violation_logit),
                F.logsigmoid(cbd_logit),
            ),
            -1,
        )

    def forward(
        self,
        spatial,
        rule,
        times_s,
        duration_s,
        valid,
        coverage,
        *,
        return_details=False,
    ):
        SpatialUtilities._check_inputs(
            spatial, rule, times_s, duration_s, valid, coverage
        )
        dtype = self.queries.dtype
        b, _, t, _, _ = spatial.shape
        relative = (times_s / duration_s[:, None]).to(dtype).masked_fill(~valid, 0)
        visible = (coverage > 0) & valid[:, :, None]
        safe_coverage = coverage.to(dtype).masked_fill(~valid[:, :, None], 0).clone()
        safe_coverage[:, :, 0] = torch.where(valid, safe_coverage[:, :, 0], 1.0)
        prior = safe_coverage.clamp_min(1e-8).log()
        rule_hidden = self.rule(rule.to(dtype))
        summaries, attention = [], []
        repeated_time = relative[:, None].expand(b, 2, t).reshape(b * 2, t)
        repeated_valid = valid[:, None].expand(b, 2, t).reshape(b * 2, t)
        for layer in range(2):
            values = spatial[:, layer].to(dtype).masked_fill(~visible[:, :, :, None], 0)
            values = F.layer_norm(values, (768,))
            keys = self.keys[layer](values)
            query = rule_hidden[:, None] + self.queries[layer][None]
            score = torch.einsum("btsd,bqd->btqs", keys, query) / math.sqrt(self.width)
            score = (score + prior[:, :, None]).masked_fill(
                safe_coverage[:, :, None] <= 0, -torch.inf
            )
            weights = score.softmax(-1)
            local = torch.einsum("btqs,btsd->btqd", weights, values)
            local = local.masked_fill(~valid[:, :, None, None], 0)
            local = local.transpose(1, 2).reshape(b * 2, t, 768)
            statistics = SpatialUtilities.temporal_statistics(
                local, repeated_time, repeated_valid
            )
            summaries.append(
                self.descriptors[layer](statistics).reshape(b, 2, self.width // 2)
            )
            if return_details:
                attention.append(weights.masked_fill(~valid[:, :, None, None], 0))
        visual = torch.cat(summaries, -1)
        branch_logits = []
        for branch in range(2):
            v = visual[:, branch]
            joint = torch.cat((v, rule_hidden, v * rule_hidden), -1)
            branch_logits.append(self.branches[branch](joint).squeeze(-1))
        cbd_logit, violation_logit = branch_logits
        log_probs = self.compose_log_probabilities(cbd_logit, violation_logit)
        if return_details:
            return log_probs, {
                "cbd_logit": cbd_logit,
                "violation_logit": violation_logit,
                "probabilities": log_probs.exp(),
                "spatial_attention": torch.stack(attention, 1),
            }
        return log_probs


def constant_inputs(rule):
    """No video ID, length, feature, or geometry reaches the null classifier."""
    b = len(rule)
    d = rule.device
    spatial = torch.zeros((1, 2, 32, 49, 768), device=d, dtype=torch.float16)
    time = torch.linspace(0, 1, 32, device=d)
    return (
        spatial.expand(b, -1, -1, -1, -1),
        rule,
        time.expand(b, -1),
        torch.ones(b, device=d),
        torch.ones((b, 32), device=d, dtype=torch.bool),
        torch.ones((1, 32, 49), device=d).expand(b, -1, -1),
    )


class ControlledReader(HierarchicalSpatialRuleHead):
    def __init__(self, arm):
        super().__init__(width=64, dropout=0.4)
        if arm not in ("full", "queryoff", "mean", "null"):
            raise ValueError(arm)
        self.arm = arm

    def forward(
        self,
        spatial,
        rule,
        times_s,
        duration_s,
        valid,
        coverage,
        *,
        return_details=False,
    ):
        if self.arm == "full":
            return super().forward(
                spatial,
                rule,
                times_s,
                duration_s,
                valid,
                coverage,
                return_details=return_details,
            )
        if self.arm == "null":
            return super().forward(
                *constant_inputs(rule), return_details=return_details
            )
        SpatialUtilities._check_inputs(
            spatial, rule, times_s, duration_s, valid, coverage
        )
        b, _, t, _, _ = spatial.shape
        dtype = self.queries.dtype
        relative = (times_s / duration_s[:, None]).to(dtype).masked_fill(~valid, 0)
        visible = (coverage > 0) & valid[:, :, None]
        safe = coverage.to(dtype).masked_fill(~valid[:, :, None], 0).clone()
        safe[:, :, 0] = torch.where(valid, safe[:, :, 0], 1.0)
        prior = safe.clamp_min(1e-8).log()
        rule_hidden = self.rule(rule.to(dtype))
        repeated_time = relative[:, None].expand(b, 2, t).reshape(b * 2, t)
        repeated_valid = valid[:, None].expand(b, 2, t).reshape(b * 2, t)
        summaries, attention = [], []
        for layer in range(2):
            values = spatial[:, layer].to(dtype).masked_fill(~visible[:, :, :, None], 0)
            values = F.layer_norm(values, (768,))
            if self.arm == "queryoff":
                keys = self.keys[layer](values)
                # Leave both original learned branch queries and remove only the input rule.
                query = self.queries[layer][None].expand(b, -1, -1)
                score = torch.einsum("btsd,bqd->btqs", keys, query) / math.sqrt(
                    self.width
                )
            else:
                # The content logits vanish, so both branches average by valid cell coverage.
                score = torch.zeros((b, t, 2, 49), dtype=dtype, device=spatial.device)
            score = (score + prior[:, :, None]).masked_fill(
                safe[:, :, None] <= 0, -torch.inf
            )
            weights = score.softmax(-1)
            local = torch.einsum("btqs,btsd->btqd", weights, values)
            local = local.masked_fill(~valid[:, :, None, None], 0)
            local = local.transpose(1, 2).reshape(b * 2, t, 768)
            statistics = SpatialUtilities.temporal_statistics(
                local, repeated_time, repeated_valid
            )
            summaries.append(
                self.descriptors[layer](statistics).reshape(b, 2, self.width // 2)
            )
            if return_details:
                attention.append(weights.masked_fill(~valid[:, :, None, None], 0))
        visual = torch.cat(summaries, -1)
        logits = []
        for branch in range(2):
            v = visual[:, branch]
            joint = torch.cat((v, rule_hidden, v * rule_hidden), -1)
            logits.append(self.branches[branch](joint).squeeze(-1))
        output = self.compose_log_probabilities(*logits)
        if return_details:
            return output, {
                "spatial_attention": torch.stack(attention, 1),
                "cbd_logit": logits[0],
                "violation_logit": logits[1],
                "probabilities": output.exp(),
            }
        return output


class TextHead(nn.Module):
    """The final P1-W rule-only head; weighting is applied by the trainer."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 3),
        )

    def forward(self, spatial, rule, times_s, duration_s, valid, coverage):
        return self.network(rule)


def make_reader(arm):
    return TextHead() if arm == "p1w" else ControlledReader(arm)
