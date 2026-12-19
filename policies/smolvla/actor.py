"""SmolVLA with language tokenization and guided flow integration."""

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAConfig, SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from ..base import GuidedActor


class SmolVLAActor(GuidedActor):
    def build_policy(self, cfg, options):
        state_dim = options["input_features"]["observation.state"].shape[0]
        config = SmolVLAConfig(**options)
        if state_dim > config.max_state_dim or self.action_dim > config.max_action_dim:
            raise ValueError("Inputs exceed SmolVLA padding dimensions")
        return SmolVLAPolicy.from_pretrained(
            cfg["checkpoint"], config=config, strict=True
        )

    def encode_observations(self, batch, text):
        out = {k: batch[k].float() / 255 for k in self.camera_keys}
        state = batch["state"]
        size = len(state)
        tokenizer = self.policy.model.vlm_with_expert.processor.tokenizer
        tokens = tokenizer(
            text + "\n",
            return_tensors="pt",
            truncation=True,
            max_length=self.policy.config.tokenizer_max_length,
        )
        out[OBS_LANGUAGE_TOKENS] = tokens.input_ids.to(state.device).expand(size, -1)
        out[OBS_LANGUAGE_ATTENTION_MASK] = (
            tokens.attention_mask.bool().to(state.device).expand(size, -1)
        )
        return out

    def guided_prediction(self, inputs, guide):
        """Cache the three SmolVLA prefixes and guide each Euler velocity."""
        from lerobot.policies.common.flow_matching import euler_integrate
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        model = self.policy.model
        state = self.policy.prepare_state(inputs)
        prefix, pad, attention = model.embed_prefix(
            *self.policy.prepare_images(inputs),
            inputs[OBS_LANGUAGE_TOKENS],
            inputs[OBS_LANGUAGE_ATTENTION_MASK],
            state=state,
        )
        _, cache = model.vlm_with_expert(
            attention_mask=make_att_2d_masks(pad, attention),
            position_ids=pad.cumsum(1) - 1,
            past_key_values=None,
            inputs_embeds=[prefix, None],
            use_cache=True,
        )

        def velocity(x, time):
            return guide(
                model.denoise_step(pad, cache, x.repeat(3, 1, 1), time.repeat(3))
            )

        cfg = self.policy.config
        noise = model.sample_noise(
            (len(state) // 3, cfg.chunk_size, cfg.max_action_dim), state.device
        )
        return euler_integrate(velocity, noise, cfg.num_steps)[:, :, : self.action_dim]
