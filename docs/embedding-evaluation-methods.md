# Embedding Evaluation Methods

Quantitative and data-driven approaches for evaluating how effectively a concept embedding is applying to generated images, beyond human visual interpretation and A/B tests vs baseline.

## CLIP-Based Metrics

### CLIP Text-Image Similarity
Encode the prompt and the output image with CLIP, compute cosine similarity. Compare scores with vs. without the embedding to measure how much it shifts the output toward the concept.

- **Why it works:** CLIP jointly embeds text and images — a higher similarity score means the image better represents the text concept.
- **Limitation:** CLIP has known blind spots for fine-grained style/texture differences.

### CLIP Directional Similarity
Measure whether the *direction* of change (baseline output → embedding output) in CLIP image space aligns with the *direction* (generic prompt → concept prompt) in CLIP text space.

- **Why it works:** Isolates the embedding's specific contribution from the base prompt's influence. A high directional similarity means the embedding is pushing the image in the intended conceptual direction.
- **Reference:** Gal et al., "StyleGAN-NADA" introduced this metric for measuring semantic direction alignment.

## Perceptual / Distribution Metrics

These require a reference set of images that represent the target concept.

### LPIPS (Learned Perceptual Image Patch Similarity)
Computes perceptual distance between generated images and reference concept images using deep features (typically from VGG or AlexNet).

- **Scale:** Lower = more perceptually similar.
- **Best for:** Comparing individual image pairs.

### DINOv2 Cosine Similarity
Self-supervised features from DINOv2 capture structural and semantic similarity better than CLIP for fine-grained concepts.

- **Why it works:** DINOv2 features are more sensitive to style, texture, and compositional elements than CLIP, which tends to focus on semantic content.
- **Best for:** Style and texture concept embeddings.

### FID (Frechet Inception Distance)
Compares the *distribution* of generated images to a reference distribution using Inception network features.

- **Requirement:** ~50+ images per set to be statistically meaningful.
- **Scale:** Lower = distributions are more similar.
- **Variant:** KID (Kernel Inception Distance) works better with smaller sample sizes.

### SSIM (Structural Similarity Index)
Measures structural similarity between image pairs.

- **Best for:** Layout and composition consistency.
- **Limitation:** Less useful for style or abstract concept embeddings.

## Embedding-Space Analysis

### Vector Cosine Similarity
Measure cosine similarity of the learned embedding vector against reference token embeddings.

- **What to look for:** How far did it drift from initialization, and in what direction relative to semantically related tokens?

### Probe Entropy / Probe Mass
If probe infrastructure exists from training (e.g., DSCI pipeline), run the same probes on inference-time hidden states to verify concept activations are firing.

- **Probe entropy:** Lower entropy = more confident concept activation.
- **Probe mass:** Higher mass in concept-relevant dimensions = stronger signal.

### Activation Patching
Run the same prompt with and without the embedding token, diff the attention maps or hidden states at specific U-Net layers.

- **What it reveals:** Where in the network the embedding has the most effect — early layers (composition), mid layers (structure), late layers (detail/style).
- **Method:** Compare cross-attention maps for the embedding token vs. a neutral token at each layer.

## Practical Implementation Priority

| Priority | Method | Ease in ComfyUI | Signal Quality |
|----------|--------|------------------|----------------|
| 1 | CLIP text-image similarity | High (existing nodes) | Good baseline |
| 2 | CLIP directional similarity | Medium (custom node) | Strong for concept drift |
| 3 | DINOv2 cosine similarity | Medium (custom node) | Best for style/texture |
| 4 | Probe entropy/mass | Depends on pipeline | Highest (if available) |
| 5 | LPIPS | Medium (existing nodes) | Good for image pairs |
| 6 | Activation patching | Low (requires hooks) | Deepest insight |
| 7 | FID/KID | Low (batch process) | Good for distributions |

## Suggested Evaluation Workflow

1. **Baseline generation:** Generate N images with the prompt, no embedding.
2. **Embedding generation:** Generate N images with the same prompt + embedding token.
3. **CLIP similarity delta:** Compare mean CLIP scores between sets — is the embedding pulling images closer to the concept?
4. **CLIP directional consistency:** Verify the direction of change aligns with intent.
5. **DINOv2 similarity to references:** If reference images exist, measure perceptual closeness.
6. **Probe analysis:** If training probes are available, verify activations at inference time.
