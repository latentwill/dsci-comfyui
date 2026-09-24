# KEF Embedding Guidance

Connect your native **MODEL**, original positive **CONDITIONING**, and a
**KEF Embedding Stack**. Send **guider** to **SamplerCustomAdvanced**.
That sampler also needs noise, a sampler, sigmas and a latent from your normal
model workflow. A regular KSampler has no GUIDER input.

Start with the defaults: **text_cfg 1**, **Independent**, **Auto**. KEF detects
Qwen Image, Qwen Image 2.1, Krea 2, FLUX.2 Klein 9B, Z Image or Anima from
MODEL. No family or injection-method setting is needed. Keep the matching
encoder, VAE and sampling setup for the model; embeddings cannot be moved
between families.

- **text_cfg:** text-versus-negative guidance. Values other than 1 require a
  negative encoding. At 1, a connected negative has no effect.
- **mix_mode:** Independent effect multipliers or normalized Style blend shares.
- **gain_mode:** Auto makes concept gain equal text CFG. Custom uses the next field.
- **concept_gain:** used only in Custom mode; 0 gives the native text-only path.

For a known distilled/Turbo checkpoint, keep CFG 1 and disconnect negative.
Standard loaders often cannot identify Base versus distilled checkpoints;
KEF reports the variant as unknown instead of guessing from filenames.

Do not connect conditioning that has already had KEF tokens applied. This
version supports global text-to-image conditioning. Regional, scheduled,
ControlNet, edit/reference conditioning and competing CFG hooks are rejected.

For Qwen Image 2.1, update ComfyUI to a build with native QwenImage21 support;
use its Qwen3-VL 8B encoder. The 8,000-step artifact is four 4,096-wide
pre-`txt_in` tokens, not an 8,000-step sampler prescription. Begin with the
official 1024px, Euler/simple, 25-step, CFG-1 text-to-image setup. For the
training project's fixed-seed 40-step CFG-3 comparison, connect an encoded
empty negative prompt; Auto applies CFG 3 to the full concept endpoint.
Native model/encoder revisions are not verified by standard ComfyUI loaders.

Runtime adapters have CPU integration coverage. GPU image quality and
checkpoint-specific strength recommendations remain unqualified.
