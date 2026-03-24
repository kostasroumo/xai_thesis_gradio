from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from typing import Any

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

from src.data.preprocessing import get_inference_transform, load_image, preprocess_pil_image
from src.explainers.gradcam_explainer import GradCAM
from src.explainers.integrated_gradients_explainer import generate_integrated_gradients
from src.explainers.lime_explainer import generate_lime
from src.explainers.occlusion_explainer import generate_occlusion
from src.models.class_names import get_imagenet_class_names
from src.models.loader import get_last_conv_layer, load_model
from src.models.predictor import predict
from src.utils.config import (
    CAM_OVERLAY_ALPHA,
    CAM_SCORE_TYPE_DEFAULT,
    IG_BASELINE_BLUR_RADIUS_DEFAULT,
    IG_INTERNAL_BATCH_SIZE_DEFAULT,
    IG_STEPS_DEFAULT,
    LIME_BASELINE_BLUR_RADIUS_DEFAULT,
    LIME_COMPACTNESS_DEFAULT,
    LIME_N_SAMPLES_DEFAULT,
    LIME_N_SEGMENTS_DEFAULT,
    LIME_PERTURBATIONS_PER_EVAL_DEFAULT,
    LIME_RANDOM_SEED_DEFAULT,
    LIME_SIGMA_DEFAULT,
    OCC_BASELINE_BLUR_RADIUS_DEFAULT,
    OCC_PATCH_SIZE_DEFAULT,
    OCC_STRIDE_DEFAULT,
    TOP_K,
)
from src.visualization.heatmaps import apply_colormap_to_cam, overlay_cam_on_image

try:
    import spaces  # type: ignore

    gpu = spaces.GPU
except Exception:

    def gpu(fn):  # type: ignore
        return fn


@lru_cache(maxsize=1)
def get_runtime_objects() -> tuple[Any, list[str], Any, Any]:
    model, weights = load_model()
    class_names = get_imagenet_class_names(weights)
    transform = get_inference_transform(weights)
    target_layer = get_last_conv_layer(model)
    return model, class_names, transform, target_layer


def pil_to_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@lru_cache(maxsize=256)
def run_analysis_cached(
    image_bytes: bytes,
    explain_method: str,
    score_type: str,
    ig_steps: int,
    ig_internal_batch_size: int,
    ig_blur_radius: float,
    occ_patch_size: int,
    occ_stride: int,
    occ_blur_radius: float,
    lime_n_samples: int,
    lime_perturbations_per_eval: int,
    lime_n_segments: int,
    lime_compactness: float,
    lime_sigma: float,
    lime_blur_radius: float,
    lime_random_seed: int,
) -> tuple[str, float, list[list[Any]], np.ndarray, np.ndarray]:
    pil_image = load_image(image_bytes)
    model, class_names, transform, target_layer = get_runtime_objects()
    input_batch = preprocess_pil_image(pil_image, transform)

    prediction = predict(model, input_batch, class_names, top_k=TOP_K)

    if explain_method == "Grad-CAM":
        gradcam = GradCAM(model, target_layer)
        try:
            cam = gradcam.generate(
                input_batch,
                target_class=prediction.predicted_index,
                score_type=score_type,
            )
        finally:
            gradcam.close()
    elif explain_method == "Integrated Gradients":
        cam = generate_integrated_gradients(
            model=model,
            input_tensor=input_batch,
            image=pil_image,
            transform=transform,
            target_class=prediction.predicted_index,
            score_type=score_type,
            n_steps=ig_steps,
            internal_batch_size=ig_internal_batch_size,
            blur_radius=ig_blur_radius,
        )
    elif explain_method == "Occlusion":
        cam = generate_occlusion(
            model=model,
            input_tensor=input_batch,
            image=pil_image,
            transform=transform,
            target_class=prediction.predicted_index,
            score_type=score_type,
            patch_size=occ_patch_size,
            stride=occ_stride,
            blur_radius=occ_blur_radius,
        )
    else:
        cam = generate_lime(
            model=model,
            input_tensor=input_batch,
            image=pil_image,
            transform=transform,
            target_class=prediction.predicted_index,
            score_type=score_type,
            n_samples=lime_n_samples,
            perturbations_per_eval=lime_perturbations_per_eval,
            n_segments=lime_n_segments,
            compactness=lime_compactness,
            sigma=lime_sigma,
            blur_radius=lime_blur_radius,
            random_seed=lime_random_seed,
        )

    heatmap_rgb = apply_colormap_to_cam(cam)
    overlay_rgb = overlay_cam_on_image(np.array(pil_image), heatmap_rgb, alpha=CAM_OVERLAY_ALPHA)

    top5_rows = [
        [
            rank,
            item.class_index,
            item.class_name,
            round(item.probability * 100, 4),
        ]
        for rank, item in enumerate(prediction.topk, start=1)
    ]

    return prediction.predicted_class, prediction.confidence, top5_rows, heatmap_rgb, overlay_rgb


@gpu
def analyze(
    image: Image.Image | None,
    explain_method: str,
    score_type: str,
    ig_steps: int,
    ig_internal_batch_size: int,
    ig_blur_radius: float,
    occ_patch_size: int,
    occ_stride: int,
    occ_blur_radius: float,
    lime_n_samples: int,
    lime_perturbations_per_eval: int,
    lime_n_segments: int,
    lime_compactness: float,
    lime_sigma: float,
    lime_blur_radius: float,
    lime_random_seed: int,
) -> tuple[str, str, pd.DataFrame, np.ndarray | None, np.ndarray | None]:
    if image is None:
        raise gr.Error("Please upload an image first.")

    try:
        image_bytes = pil_to_bytes(image.convert("RGB"))
        predicted_class, confidence, top5_rows, heatmap_rgb, overlay_rgb = run_analysis_cached(
            image_bytes=image_bytes,
            explain_method=explain_method,
            score_type=score_type,
            ig_steps=int(ig_steps),
            ig_internal_batch_size=int(ig_internal_batch_size),
            ig_blur_radius=float(ig_blur_radius),
            occ_patch_size=int(occ_patch_size),
            occ_stride=int(occ_stride),
            occ_blur_radius=float(occ_blur_radius),
            lime_n_samples=int(lime_n_samples),
            lime_perturbations_per_eval=int(lime_perturbations_per_eval),
            lime_n_segments=int(lime_n_segments),
            lime_compactness=float(lime_compactness),
            lime_sigma=float(lime_sigma),
            lime_blur_radius=float(lime_blur_radius),
            lime_random_seed=int(lime_random_seed),
        )
    except Exception as exc:
        raise gr.Error(f"Analysis failed: {exc}") from exc

    confidence_text = f"{confidence * 100:.2f}%"
    top5_df = pd.DataFrame(
        top5_rows,
        columns=["Rank", "Class Index", "Class Name", "Probability (%)"],
    )
    return predicted_class, confidence_text, top5_df, heatmap_rgb, overlay_rgb


with gr.Blocks(title="XAI Gradio App") as demo:
    gr.Markdown("# Explainable AI Image Analyzer")
    gr.Markdown(
        "Upload an image, select explanation method, and get prediction + heatmaps. "
        "This app uses official pretrained torchvision ResNet50 weights."
    )

    with gr.Row():
        image_input = gr.Image(type="pil", label="Upload Image")
        with gr.Column():
            method_input = gr.Dropdown(
                label="Explainability Method",
                choices=["Grad-CAM", "Integrated Gradients", "Occlusion", "LIME"],
                value="Grad-CAM",
            )
            score_type_input = gr.Radio(
                label="Score Type",
                choices=["logit", "prob"],
                value=CAM_SCORE_TYPE_DEFAULT,
            )
            run_button = gr.Button("Run Analysis", variant="primary")

    with gr.Accordion("Method Settings", open=False):
        with gr.Row():
            ig_steps_input = gr.Slider(10, 300, value=IG_STEPS_DEFAULT, step=10, label="IG steps")
            ig_internal_bs_input = gr.Slider(
                1,
                64,
                value=IG_INTERNAL_BATCH_SIZE_DEFAULT,
                step=1,
                label="IG internal batch size",
            )
            ig_blur_input = gr.Slider(
                0.0,
                15.0,
                value=float(IG_BASELINE_BLUR_RADIUS_DEFAULT),
                step=0.5,
                label="IG blur radius",
            )

        with gr.Row():
            occ_patch_input = gr.Slider(4, 64, value=OCC_PATCH_SIZE_DEFAULT, step=2, label="Occlusion patch")
            occ_stride_input = gr.Slider(1, 64, value=OCC_STRIDE_DEFAULT, step=1, label="Occlusion stride")
            occ_blur_input = gr.Slider(
                0.0,
                15.0,
                value=float(OCC_BASELINE_BLUR_RADIUS_DEFAULT),
                step=0.5,
                label="Occlusion blur radius",
            )

        with gr.Row():
            lime_samples_input = gr.Slider(
                100,
                2000,
                value=LIME_N_SAMPLES_DEFAULT,
                step=50,
                label="LIME samples",
            )
            lime_pert_eval_input = gr.Slider(
                16,
                256,
                value=LIME_PERTURBATIONS_PER_EVAL_DEFAULT,
                step=16,
                label="LIME perturbations/eval",
            )
            lime_segments_input = gr.Slider(
                20,
                300,
                value=LIME_N_SEGMENTS_DEFAULT,
                step=10,
                label="LIME SLIC segments",
            )

        with gr.Row():
            lime_compactness_input = gr.Slider(
                1.0,
                40.0,
                value=float(LIME_COMPACTNESS_DEFAULT),
                step=0.5,
                label="LIME SLIC compactness",
            )
            lime_sigma_input = gr.Slider(
                0.0,
                5.0,
                value=float(LIME_SIGMA_DEFAULT),
                step=0.1,
                label="LIME SLIC sigma",
            )
            lime_blur_input = gr.Slider(
                0.0,
                15.0,
                value=float(LIME_BASELINE_BLUR_RADIUS_DEFAULT),
                step=0.5,
                label="LIME blur radius",
            )

        lime_seed_input = gr.Number(label="LIME random seed", value=LIME_RANDOM_SEED_DEFAULT, precision=0)

    with gr.Row():
        predicted_class_output = gr.Textbox(label="Predicted Class")
        confidence_output = gr.Textbox(label="Confidence")

    top5_output = gr.Dataframe(label="Top-5 Classes", interactive=False)

    with gr.Row():
        heatmap_output = gr.Image(type="numpy", label="Heatmap")
        overlay_output = gr.Image(type="numpy", label="Overlay")

    run_button.click(
        fn=analyze,
        inputs=[
            image_input,
            method_input,
            score_type_input,
            ig_steps_input,
            ig_internal_bs_input,
            ig_blur_input,
            occ_patch_input,
            occ_stride_input,
            occ_blur_input,
            lime_samples_input,
            lime_pert_eval_input,
            lime_segments_input,
            lime_compactness_input,
            lime_sigma_input,
            lime_blur_input,
            lime_seed_input,
        ],
        outputs=[
            predicted_class_output,
            confidence_output,
            top5_output,
            heatmap_output,
            overlay_output,
        ],
    )


demo.queue(max_size=20)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
