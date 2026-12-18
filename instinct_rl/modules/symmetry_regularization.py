"""Sagittal (x-z plane) symmetry transforms, data augmentation, and mirror losses for legged RL."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import torch
from torch import nn

DEFAULT_OBS_TERM_RULES: dict[str, str] = {
    "base_lin_vel": "polar_vec3",
    "projected_gravity": "polar_vec3",
    "base_ang_vel": "axial_vec3",
    "velocity_commands": "vel_cmd3",
    "joint_pos": "joints",
    "joint_pos_rel": "joints",
    "joint_vel": "joints",
    "joint_vel_rel": "joints",
    "actions": "joints",
    "last_action": "joints",
    "terrain": "heightmap",
    "height_scan": "heightmap",
    "depth_image": "image_hflip",
    "rgb_image": "image_hflip",
}

_VEC3_SIGNS: dict[str, tuple[float, float, float]] = {
    "polar_vec3": (1.0, -1.0, 1.0),
    "axial_vec3": (-1.0, 1.0, -1.0),
    "vel_cmd3": (1.0, -1.0, -1.0),
}


class FlatSymmetryMap(nn.Module):
    """Vectorized involution ``x[..., perm] * sign`` for flat observation or action tensors."""

    perm: torch.Tensor
    sign: torch.Tensor

    def __init__(self, perm: torch.Tensor, sign: torch.Tensor) -> None:
        super().__init__()
        if perm.ndim != 1 or sign.shape != perm.shape:
            raise ValueError(f"Expected matching 1D perm and sign, got {tuple(perm.shape)} and {tuple(sign.shape)}.")
        perm_long = perm.to(dtype=torch.long)
        sign_float = sign.to(dtype=torch.float32)
        dim = perm_long.numel()
        if dim > 0:
            if int(perm_long.min()) < 0 or int(perm_long.max()) >= dim:
                raise ValueError(f"Permutation indices out of range [0, {dim}).")
            identity = torch.arange(dim, dtype=torch.long, device=perm_long.device)
            if not torch.equal(perm_long[perm_long], identity):
                raise ValueError("Permutation is not an involution (perm[perm] != arange(dim)).")
            if not torch.allclose(sign_float * sign_float[perm_long], torch.ones_like(sign_float)):
                raise ValueError("Sign vector is not consistent with permutation (sign * sign[perm] != 1).")

        self.dim = dim
        self.register_buffer("perm", perm_long, persistent=False)
        self.register_buffer("sign", sign_float, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.dim:
            raise ValueError(f"Expected last dimension {self.dim}, got {x.shape[-1]} (shape {tuple(x.shape)}).")
        if self.perm.device != x.device:
            self.perm = self.perm.to(device=x.device)
            self.sign = self.sign.to(device=x.device)
        sign = self.sign if self.sign.dtype == x.dtype else self.sign.to(dtype=x.dtype)
        return x[..., self.perm] * sign


def concat_symmetry_maps(maps: Sequence[FlatSymmetryMap]) -> FlatSymmetryMap:
    """Concatenate multiple :class:`FlatSymmetryMap` instances sequentially along the feature dimension."""
    if not maps:
        raise ValueError("maps must not be empty.")
    if len(maps) == 1:
        return maps[0]
    device = maps[0].perm.device
    perm_parts: list[torch.Tensor] = []
    sign_parts: list[torch.Tensor] = []
    offset = 0
    for sym_map in maps:
        perm_parts.append(offset + sym_map.perm.to(device=device))
        sign_parts.append(sym_map.sign.to(device=device))
        offset += sym_map.dim
    return FlatSymmetryMap(torch.cat(perm_parts), torch.cat(sign_parts))


class RobotSymmetryTransform(nn.Module):
    """Robot-agnostic sagittal-plane (y -> -y) symmetry transform for observations and actions.

    Supports both Isaac Lab observation-manager layouts (via :meth:`build_obs_map` over
    ``obs_segments``) and standalone proprioception/heightmap helpers. Heightmaps follow
    Isaac Lab's :class:`GridPatternCfg` ``"xy"`` ordering by default, where rays are flattened
    in ``(L_y, L_x)`` row-major order and mirroring ``y -> -y`` flips along ``dim=-2``.
    """

    joint_perm: torch.Tensor
    joint_sign: torch.Tensor
    heightmap_perm: torch.Tensor

    def __init__(
        self,
        left_idx: Sequence[int],
        right_idx: Sequence[int],
        negate_idx: Sequence[int],
        num_joints: int | None = None,
        heightmap_shape: Sequence[int] = (16, 11),
        heightmap_ordering: Literal["xy", "yx"] = "xy",
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        if len(left_idx) == 0 or len(left_idx) != len(right_idx):
            raise ValueError(f"left_idx ({len(left_idx)}) and right_idx ({len(right_idx)}) must be non-empty and match.")
        if len(set(left_idx)) != len(left_idx) or len(set(right_idx)) != len(right_idx):
            raise ValueError("left_idx and right_idx must not contain duplicate indices.")
        if set(left_idx) & set(right_idx):
            raise ValueError("left_idx and right_idx must be disjoint.")

        if num_joints is None:
            num_joints = max(max(left_idx), max(right_idx), max(negate_idx, default=-1)) + 1
        if num_joints <= 0:
            raise ValueError(f"num_joints must be positive, got {num_joints}.")

        all_indices = list(left_idx) + list(right_idx) + list(negate_idx)
        if any(idx < 0 or idx >= num_joints for idx in all_indices):
            raise ValueError(f"Joint index out of range [0, {num_joints}): {all_indices}.")

        if heightmap_ordering not in ("xy", "yx"):
            raise ValueError(f"heightmap_ordering must be 'xy' or 'yx', got {heightmap_ordering!r}.")
        if len(heightmap_shape) != 2 or heightmap_shape[0] <= 0 or heightmap_shape[1] <= 0:
            raise ValueError(f"heightmap_shape must be two positive ints (L_x, L_y), got {heightmap_shape}.")

        torch_device = torch.device(device) if device is not None else None
        self.num_joints = int(num_joints)
        self.hm_shape = (int(heightmap_shape[0]), int(heightmap_shape[1]))
        self.heightmap_ordering = heightmap_ordering

        joint_perm = torch.arange(self.num_joints, dtype=torch.long, device=torch_device)
        left_t = torch.tensor(list(left_idx), dtype=torch.long, device=torch_device)
        right_t = torch.tensor(list(right_idx), dtype=torch.long, device=torch_device)
        joint_perm[left_t] = right_t
        joint_perm[right_t] = left_t

        joint_sign = torch.ones(self.num_joints, dtype=torch.float32, device=torch_device)
        if len(negate_idx) > 0:
            negate_t = torch.tensor(sorted(set(negate_idx)), dtype=torch.long, device=torch_device)
            joint_sign[negate_t] = -1.0

        if not torch.allclose(joint_sign * joint_sign[joint_perm], torch.ones_like(joint_sign)):
            raise ValueError(
                "negate_idx must include both swapped counterparts of every negated joint pair "
                "so mirror(mirror(x)) == x."
            )

        l_x, l_y = self.hm_shape
        hm_grid = torch.arange(l_x * l_y, dtype=torch.long, device=torch_device)
        if heightmap_ordering == "xy":
            heightmap_perm = hm_grid.reshape(l_y, l_x).flip(dims=[0]).reshape(-1)
        else:
            heightmap_perm = hm_grid.reshape(l_x, l_y).flip(dims=[1]).reshape(-1)

        self.register_buffer("joint_perm", joint_perm, persistent=False)
        self.register_buffer("joint_sign", joint_sign, persistent=False)
        self.register_buffer("heightmap_perm", heightmap_perm, persistent=False)

        self._action_map = FlatSymmetryMap(self.joint_perm, self.joint_sign)
        self._heightmap_map = FlatSymmetryMap(
            self.heightmap_perm,
            torch.ones(l_x * l_y, dtype=torch.float32, device=torch_device),
        )
        self._proprio_map_no_lin = self._build_proprio_map(hist_len=1, include_lin_vel=False)
        self._proprio_map_lin = self._build_proprio_map(hist_len=1, include_lin_vel=True)
        self._history_maps: dict[tuple[int, bool], FlatSymmetryMap] = {}

    @classmethod
    def from_joint_names(
        cls,
        joint_names: Sequence[str],
        *,
        left_prefix: str = "L_",
        right_prefix: str = "R_",
        negate_suffixes: Sequence[str] = (),
        center_negate_names: Sequence[str] = (),
        heightmap_shape: Sequence[int] = (16, 11),
        heightmap_ordering: Literal["xy", "yx"] = "xy",
        device: str | torch.device | None = None,
    ) -> RobotSymmetryTransform:
        """Derive ``left_idx``, ``right_idx``, and ``negate_idx`` from a canonical joint name list."""
        if not joint_names:
            raise ValueError("joint_names must not be empty.")
        if len(set(joint_names)) != len(joint_names):
            raise ValueError(f"joint_names contains duplicates: {joint_names}.")
        if not left_prefix or not right_prefix or left_prefix == right_prefix:
            raise ValueError(f"Invalid left_prefix={left_prefix!r} / right_prefix={right_prefix!r}.")

        name_to_idx = {name: idx for idx, name in enumerate(joint_names)}
        left_idx: list[int] = []
        right_idx: list[int] = []
        paired_right: set[int] = set()

        for idx, name in enumerate(joint_names):
            if name.startswith(left_prefix):
                counterpart = right_prefix + name[len(left_prefix) :]
                if counterpart not in name_to_idx:
                    raise ValueError(f"Left joint {name!r} has no counterpart {counterpart!r} in joint_names.")
                r_idx = name_to_idx[counterpart]
                left_idx.append(idx)
                right_idx.append(r_idx)
                paired_right.add(r_idx)

        for idx, name in enumerate(joint_names):
            if name.startswith(right_prefix) and idx not in paired_right:
                counterpart = left_prefix + name[len(right_prefix) :]
                raise ValueError(f"Right joint {name!r} has no counterpart {counterpart!r} in joint_names.")

        suffix_tuple = tuple(negate_suffixes)
        center_set = set(center_negate_names)
        unknown_centers = center_set - set(name_to_idx)
        if unknown_centers:
            raise ValueError(f"center_negate_names not found in joint_names: {sorted(unknown_centers)}.")

        negate_idx = [
            idx
            for idx, name in enumerate(joint_names)
            if (suffix_tuple and name.endswith(suffix_tuple)) or (name in center_set)
        ]

        return cls(
            left_idx=left_idx,
            right_idx=right_idx,
            negate_idx=negate_idx,
            num_joints=len(joint_names),
            heightmap_shape=heightmap_shape,
            heightmap_ordering=heightmap_ordering,
            device=device,
        )

    @classmethod
    def from_cfg(
        cls,
        cfg: Mapping[str, Any] | RobotSymmetryTransform,
        device: str | torch.device | None = None,
    ) -> RobotSymmetryTransform:
        """Construct from a serialized configuration mapping (joint names or explicit index lists)."""
        if isinstance(cfg, cls):
            return cfg.to(device) if device is not None else cfg
        hm_shape = tuple(cfg.get("heightmap_shape", (16, 11)))
        hm_ordering: Literal["xy", "yx"] = cfg.get("heightmap_ordering", "xy")
        if cfg.get("joint_names") is not None:
            return cls.from_joint_names(
                cfg["joint_names"],
                left_prefix=cfg.get("left_prefix", "L_"),
                right_prefix=cfg.get("right_prefix", "R_"),
                negate_suffixes=cfg.get("negate_suffixes") or (),
                center_negate_names=cfg.get("center_negate_names") or (),
                heightmap_shape=hm_shape,
                heightmap_ordering=hm_ordering,
                device=device,
            )
        if "left_idx" not in cfg or "right_idx" not in cfg:
            raise ValueError("symmetry cfg must provide either 'joint_names' or ('left_idx' and 'right_idx').")
        return cls(
            left_idx=cfg["left_idx"],
            right_idx=cfg["right_idx"],
            negate_idx=cfg.get("negate_idx") or (),
            num_joints=cfg.get("num_joints"),
            heightmap_shape=hm_shape,
            heightmap_ordering=hm_ordering,
            device=device,
        )

    def _build_proprio_map(self, hist_len: int, include_lin_vel: bool) -> FlatSymmetryMap:
        segments: dict[str, tuple[int, ...]] = {}
        if include_lin_vel:
            segments["base_lin_vel"] = (hist_len * 3,)
        segments["base_ang_vel"] = (hist_len * 3,)
        segments["projected_gravity"] = (hist_len * 3,)
        segments["velocity_commands"] = (hist_len * 3,)
        segments["joint_pos"] = (hist_len * self.num_joints,)
        segments["joint_vel"] = (hist_len * self.num_joints,)
        segments["actions"] = (hist_len * self.num_joints,)
        return self.build_obs_map(segments)

    def mirror_joints(self, x: torch.Tensor) -> torch.Tensor:
        return self._action_map(x)

    def mirror_action(self, a: torch.Tensor) -> torch.Tensor:
        return self._action_map(a)

    def mirror_perception(self, o_p: torch.Tensor) -> torch.Tensor:
        return self._heightmap_map(o_p)

    def mirror_proprio(self, o_n: torch.Tensor, include_lin_vel: bool = False) -> torch.Tensor:
        sym_map = self._proprio_map_lin if include_lin_vel else self._proprio_map_no_lin
        if o_n.shape[-1] != sym_map.dim:
            raise ValueError(
                f"Expected proprio dimension {sym_map.dim} "
                f"(include_lin_vel={include_lin_vel}, num_joints={self.num_joints}), got {o_n.shape[-1]}."
            )
        return sym_map(o_n)

    def mirror_history(
        self,
        o_n_hist: torch.Tensor,
        hist_len: int,
        include_lin_vel: bool = False,
        time_major: bool = False,
    ) -> torch.Tensor:
        if hist_len <= 0:
            raise ValueError(f"hist_len must be positive, got {hist_len}.")
        frame_dim = (12 if include_lin_vel else 9) + 3 * self.num_joints
        expected_dim = hist_len * frame_dim
        if o_n_hist.shape[-1] != expected_dim:
            raise ValueError(
                f"Expected history dimension {expected_dim} "
                f"(hist_len={hist_len}, frame_dim={frame_dim}), got {o_n_hist.shape[-1]}."
            )
        leading = o_n_hist.shape[:-1]
        if time_major:
            x = o_n_hist.reshape(*leading, hist_len, frame_dim)
            return self.mirror_proprio(x, include_lin_vel=include_lin_vel).reshape(*leading, expected_dim)

        key = (int(hist_len), bool(include_lin_vel))
        sym_map = self._history_maps.get(key)
        if sym_map is None:
            sym_map = self._build_proprio_map(hist_len=key[0], include_lin_vel=key[1])
            self._history_maps[key] = sym_map
        return sym_map(o_n_hist)

    def build_obs_map(
        self,
        obs_segments: Mapping[str, tuple[int, ...]],
        term_rules: Mapping[str, str] | None = None,
        ignore_terms: Sequence[str] = (),
    ) -> FlatSymmetryMap:
        """Build a compiled :class:`FlatSymmetryMap` from ordered ``obs_segments``."""
        if not obs_segments:
            raise ValueError("obs_segments must not be empty.")

        rules = dict(DEFAULT_OBS_TERM_RULES)
        if term_rules:
            rules.update(term_rules)
        ignored = set(ignore_terms)

        device = self.joint_perm.device
        perm_parts: list[torch.Tensor] = []
        sign_parts: list[torch.Tensor] = []
        offset = 0
        hm_size = self.hm_shape[0] * self.hm_shape[1]

        for term_name, shape in obs_segments.items():
            size = int(math.prod(shape))
            if size <= 0:
                raise ValueError(f"Observation term {term_name!r} has non-positive size for shape {shape}.")

            if term_name in ignored:
                rule = "identity"
            elif term_name in rules:
                rule = rules[term_name]
            else:
                raise KeyError(
                    f"No symmetry rule registered for observation term {term_name!r}. "
                    f"Pass term_rules or ignore_terms."
                )

            if rule == "identity":
                perm = offset + torch.arange(size, dtype=torch.long, device=device)
                sign = torch.ones(size, dtype=torch.float32, device=device)
            elif rule in _VEC3_SIGNS:
                if size % 3 != 0:
                    raise ValueError(f"Term {term_name!r} with rule {rule!r} expects size divisible by 3, got {shape}.")
                repeats = size // 3
                perm = offset + torch.arange(size, dtype=torch.long, device=device)
                sign = torch.tensor(_VEC3_SIGNS[rule], dtype=torch.float32, device=device).repeat(repeats)
            elif rule == "joints":
                if size % self.num_joints != 0:
                    raise ValueError(
                        f"Term {term_name!r} with rule 'joints' expects size divisible by "
                        f"{self.num_joints}, got {shape}."
                    )
                repeats = size // self.num_joints
                frame_offsets = (
                    offset + torch.arange(repeats, dtype=torch.long, device=device).unsqueeze(1) * self.num_joints
                )
                perm = (frame_offsets + self.joint_perm.unsqueeze(0)).reshape(-1)
                sign = self.joint_sign.repeat(repeats)
            elif rule == "heightmap":
                if size % hm_size != 0:
                    raise ValueError(
                        f"Term {term_name!r} with rule 'heightmap' expects size divisible by {hm_size}, got {shape}."
                    )
                repeats = size // hm_size
                frame_offsets = offset + torch.arange(repeats, dtype=torch.long, device=device).unsqueeze(1) * hm_size
                perm = (frame_offsets + self.heightmap_perm.unsqueeze(0)).reshape(-1)
                sign = torch.ones(size, dtype=torch.float32, device=device)
            elif rule == "image_hflip":
                if len(shape) < 2:
                    raise ValueError(f"Term {term_name!r} with rule 'image_hflip' expects >=2D shape, got {shape}.")
                perm = (
                    offset
                    + torch.arange(size, dtype=torch.long, device=device).reshape(*shape).flip(dims=[-1]).reshape(-1)
                )
                sign = torch.ones(size, dtype=torch.float32, device=device)
            elif rule == "swap_lr_halves":
                if size % 2 != 0:
                    raise ValueError(f"Term {term_name!r} with rule 'swap_lr_halves' expects even size, got {shape}.")
                half = size // 2
                idx = torch.arange(size, dtype=torch.long, device=device)
                perm = offset + torch.cat([idx[half:], idx[:half]])
                sign = torch.ones(size, dtype=torch.float32, device=device)
            elif rule == "swap_adjacent_pairs":
                if size % 2 != 0:
                    raise ValueError(
                        f"Term {term_name!r} with rule 'swap_adjacent_pairs' expects even size, got {shape}."
                    )
                idx = torch.arange(size, dtype=torch.long, device=device).reshape(-1, 2).flip(dims=[1]).reshape(-1)
                perm = offset + idx
                sign = torch.ones(size, dtype=torch.float32, device=device)
            else:
                raise ValueError(f"Unknown symmetry rule {rule!r} for observation term {term_name!r}.")

            perm_parts.append(perm)
            sign_parts.append(sign)
            offset += size

        return FlatSymmetryMap(torch.cat(perm_parts), torch.cat(sign_parts))

    def symmetry_loss(
        self,
        mu: torch.Tensor,
        mu_sym: torch.Tensor,
        mask: torch.Tensor | None = None,
        detach_target: bool = False,
    ) -> torch.Tensor:
        """Compute MSE between mirrored policy output ``mu_sym`` and ``mirror_action(mu)``."""
        target = self.mirror_action(mu.detach() if detach_target else mu)
        sq_err = (mu_sym - target).pow(2).mean(dim=-1)
        if mask is not None:
            mask_f = mask.to(device=sq_err.device, dtype=sq_err.dtype)
            return (sq_err * mask_f).sum() / mask_f.sum().clamp_min(1.0)
        return sq_err.mean()


def _mirror_with_normalizer(
    x: torch.Tensor,
    sym_map: FlatSymmetryMap,
    normalizer: nn.Module | None,
) -> torch.Tensor:
    if normalizer is not None and hasattr(normalizer, "inverse") and hasattr(normalizer, "normalize"):
        return normalizer.normalize(sym_map(normalizer.inverse(x)))
    return sym_map(x)


class PpoSymmetryHandler:
    """Encapsulates PPO policy/critic symmetry data augmentation and mirror regularization."""

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        self.transform = RobotSymmetryTransform.from_cfg(cfg)
        self.use_data_augmentation = bool(cfg.get("use_data_augmentation", False))
        self.mirror_loss_coef = float(cfg.get("mirror_loss_coef", 0.0))
        self.critic_mirror_loss_coef = float(cfg.get("critic_mirror_loss_coef", 0.0))
        self.detach_target = bool(cfg.get("detach_target", False))
        self.term_rules = dict(cfg.get("term_rules") or {})
        self.ignore_terms = tuple(cfg.get("ignore_terms") or ())

        self.policy_obs_sym: FlatSymmetryMap | None = None
        self.critic_obs_sym: FlatSymmetryMap | None = None
        self._policy_norm: nn.Module | None = None
        self._critic_norm: nn.Module | None = None

    @property
    def enabled(self) -> bool:
        return self.use_data_augmentation or self.mirror_loss_coef > 0.0 or self.critic_mirror_loss_coef > 0.0

    def bind(
        self,
        obs_format: Mapping[str, Mapping[str, tuple[int, ...]]],
        critic_obs_groups: Sequence[str] | None = None,
        is_recurrent: bool = False,
        device: str | torch.device = "cpu",
    ) -> None:
        if not self.enabled:
            return
        if is_recurrent:
            raise ValueError("PPO symmetry is currently only supported for non-recurrent policies.")
        self.transform.to(device)
        self.policy_obs_sym = self.transform.build_obs_map(
            obs_format["policy"],
            term_rules=self.term_rules,
            ignore_terms=self.ignore_terms,
        )
        if critic_obs_groups is not None:
            self.critic_obs_sym = concat_symmetry_maps(
                [
                    self.transform.build_obs_map(
                        obs_format[group],
                        term_rules=self.term_rules,
                        ignore_terms=self.ignore_terms,
                    )
                    for group in critic_obs_groups
                ]
            )
        else:
            critic_key = "critic" if "critic" in obs_format else "policy"
            self.critic_obs_sym = self.transform.build_obs_map(
                obs_format[critic_key],
                term_rules=self.term_rules,
                ignore_terms=self.ignore_terms,
            )

    def set_normalizers(self, normalizers: Mapping[str, nn.Module] | None) -> None:
        norms = normalizers or {}
        self._policy_norm = norms.get("policy")
        self._critic_norm = norms.get("critic", self._policy_norm)

    def mirror_policy_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if self.policy_obs_sym is None:
            raise RuntimeError("PpoSymmetryHandler.bind() must be called before mirroring observations.")
        return _mirror_with_normalizer(obs, self.policy_obs_sym, self._policy_norm)

    def mirror_critic_obs(self, critic_obs: torch.Tensor) -> torch.Tensor:
        if self.critic_obs_sym is None:
            raise RuntimeError("PpoSymmetryHandler.bind() must be called before mirroring critic observations.")
        return _mirror_with_normalizer(critic_obs, self.critic_obs_sym, self._critic_norm)

    @torch.no_grad()
    def symmetrize_action_std(self, actor_critic: nn.Module) -> None:
        """Project learnable action noise ``std`` onto the symmetric subspace ``std[L] == std[R]``."""
        if not self.enabled or not hasattr(actor_critic, "std"):
            return
        std = actor_critic.std
        if isinstance(std, torch.Tensor) and std.numel() == self.transform.num_joints:
            perm = self.transform.joint_perm.to(device=std.device)
            std.copy_(0.5 * (std + std[perm]))

    def augment_minibatch(self, minibatch: Any) -> tuple[Any, int]:
        orig_b = int(minibatch.obs.shape[0])
        if not self.use_data_augmentation:
            return minibatch, orig_b

        obs_sym = self.mirror_policy_obs(minibatch.obs)
        critic_sym = self.mirror_critic_obs(minibatch.critic_obs) if minibatch.critic_obs is not None else None
        act_sym = self.transform.mirror_action(minibatch.actions)

        # Since M is an orthogonal involution (|det M| = 1), the sampling density of a' = M(a)
        # under a ~ pi_old(. | s) is q(a' | M(s)) = pi_old(a | s), so old_actions_log_prob is
        # the exact importance-sampling denominator (Mittal et al., ICRA 2024).
        aug_minibatch = minibatch._replace(
            obs=torch.cat([minibatch.obs, obs_sym], dim=0),
            critic_obs=torch.cat([minibatch.critic_obs, critic_sym], dim=0) if critic_sym is not None else None,
            actions=torch.cat([minibatch.actions, act_sym], dim=0),
            values=torch.cat([minibatch.values, minibatch.values], dim=0),
            advantages=torch.cat([minibatch.advantages, minibatch.advantages], dim=0),
            returns=torch.cat([minibatch.returns, minibatch.returns], dim=0),
            old_actions_log_prob=torch.cat([minibatch.old_actions_log_prob, minibatch.old_actions_log_prob], dim=0),
            value_masks=(
                torch.cat([minibatch.value_masks, minibatch.value_masks], dim=0)
                if minibatch.value_masks is not None
                else None
            ),
        )
        return aug_minibatch, orig_b

    def compute_losses(
        self,
        actor_critic: nn.Module,
        minibatch: Any,
        mu_batch: torch.Tensor,
        value_batch: torch.Tensor,
        orig_batch_size: int,
        active_orig: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        extra: dict[str, torch.Tensor] = {}

        if self.mirror_loss_coef > 0.0:
            if self.use_data_augmentation:
                mu_orig = mu_batch[:orig_batch_size]
                mu_sym = mu_batch[orig_batch_size:]
            else:
                mu_orig = mu_batch
                mu_sym = actor_critic.act_inference(self.mirror_policy_obs(minibatch.obs))
            extra["symmetry_loss"] = self.transform.symmetry_loss(
                mu_orig,
                mu_sym,
                mask=active_orig,
                detach_target=self.detach_target,
            )

        if self.critic_mirror_loss_coef > 0.0:
            if self.use_data_augmentation:
                v_orig = value_batch[:orig_batch_size]
                v_sym = value_batch[orig_batch_size:]
            else:
                v_orig = value_batch
                critic_in = minibatch.critic_obs if minibatch.critic_obs is not None else minibatch.obs
                v_sym = actor_critic.evaluate(self.mirror_critic_obs(critic_in))
            v_target = v_orig.detach() if self.detach_target else v_orig
            sq_err = (v_sym - v_target).pow(2)
            if minibatch.value_masks is not None:
                v_mask = minibatch.value_masks[:orig_batch_size].to(device=sq_err.device, dtype=sq_err.dtype)
                extra["critic_symmetry_loss"] = (sq_err * v_mask).sum() / v_mask.sum().clamp_min(1.0)
            else:
                extra["critic_symmetry_loss"] = sq_err.mean()

        return extra


class AmpSymmetryHandler:
    """Encapsulates WASABI/AMP discriminator batch augmentation and reward symmetrization."""

    def __init__(self, cfg: Mapping[str, Any]) -> None:
        self.transform = RobotSymmetryTransform.from_cfg(cfg)
        self.use_data_augmentation = bool(cfg.get("use_data_augmentation", True))
        self.symmetrize_reward = bool(cfg.get("symmetrize_reward", True))
        self.term_rules = dict(cfg.get("term_rules") or {})
        self.ignore_terms = tuple(cfg.get("ignore_terms") or ())
        self.amp_obs_sym: FlatSymmetryMap | None = None

    @property
    def enabled(self) -> bool:
        return self.use_data_augmentation or self.symmetrize_reward

    def bind(
        self,
        amp_obs_segments: Mapping[str, tuple[int, ...]],
        is_recurrent: bool = False,
        device: str | torch.device = "cpu",
    ) -> None:
        if not self.enabled:
            return
        if is_recurrent:
            raise ValueError("AMP symmetry is currently only supported for non-recurrent discriminators.")
        self.transform.to(device)
        self.amp_obs_sym = self.transform.build_obs_map(
            amp_obs_segments,
            term_rules=self.term_rules,
            ignore_terms=self.ignore_terms,
        )

    def augment_amp_minibatch(self, amp_minibatch: Any) -> Any:
        if not self.use_data_augmentation:
            return amp_minibatch
        if self.amp_obs_sym is None:
            raise RuntimeError("AmpSymmetryHandler.bind() must be called before augment_amp_minibatch().")
        actor_sym = self.amp_obs_sym(amp_minibatch.actor_states)
        ref_sym = self.amp_obs_sym(amp_minibatch.reference_states)
        return amp_minibatch._replace(
            actor_states=torch.cat([amp_minibatch.actor_states, actor_sym], dim=0),
            reference_states=torch.cat([amp_minibatch.reference_states, ref_sym], dim=0),
            masks=(
                torch.cat([amp_minibatch.masks, amp_minibatch.masks], dim=0)
                if amp_minibatch.masks is not None
                else None
            ),
        )

    def evaluate_discriminator_logits(self, discriminator: nn.Module, actor_state: torch.Tensor) -> torch.Tensor:
        if not self.symmetrize_reward:
            return discriminator(actor_state)
        if self.amp_obs_sym is None:
            raise RuntimeError("AmpSymmetryHandler.bind() must be called before evaluate_discriminator_logits().")
        batch_size = int(actor_state.shape[0])
        both = discriminator(torch.cat([actor_state, self.amp_obs_sym(actor_state)], dim=0))
        return 0.5 * (both[:batch_size] + both[batch_size:])
