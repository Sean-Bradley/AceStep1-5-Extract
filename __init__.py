"""
SBCODE ACE-Step
-------------------

Instrument extraction using ComfyUI's existing ACE-Step 1.5:
    - MODEL
    - CLIP
    - VAE

Returns an AUDIO output.

This version keeps the original source audio latent separate from
the reference-audio conditioning path.
"""

import asyncio
import hashlib
import json
import logging
import math
import os
import shutil

import av
import torch
from aiohttp import web

import comfy.audio
import comfy.model_management
import comfy.sample
import folder_paths
import server
from comfy_extras.nodes_audio import load as load_audio_file
from comfy_api.latest import IO, UI

TRACKS = [
    "vocals",
    "backing_vocals",
    "drums",
    "bass",
    "guitar",
    "keyboard",
    "percussion",
    "strings",
    "synth",
    "fx",
    "brass",
    "woodwinds"
]

NORMALIZATION_PEAK = 10 ** (-1 / 20)
VAE_ENCODE_TILE_SIZE_SAMPLES = 2048 * 2048
VAE_ENCODE_TILE_OVERLAP_SAMPLES = 128 * 2048
SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".mp4", ".wav", ".ogg", ".opus", ".flac"}


def _normalize_preview_audio(source_path, output_path):
    with av.open(source_path, mode="r") as source:
        if not source.streams.audio:
            raise OSError("Preview file does not contain an audio stream.")

        stream = source.streams.audio[0]
        sample_rate = stream.codec_context.sample_rate
        channels = stream.channels
        layout = {1: "mono", 2: "stereo"}.get(channels)
        if not sample_rate or layout is None:
            raise OSError("Preview audio has an unsupported format.")

        resampler = av.AudioResampler(
            format="fltp",
            layout=layout,
            rate=sample_rate,
        )
        frames = []
        for frame in source.decode(streams=stream.index):
            frames.extend(resampler.resample(frame))
        frames.extend(resampler.resample(None))

    if not frames:
        raise OSError("Preview file does not contain decodable audio.")

    waveform = torch.cat(
        [torch.from_numpy(frame.to_ndarray()) for frame in frames],
        dim=1,
    )
    peak = waveform.abs().max().item()
    if peak > 0:
        waveform.mul_(NORMALIZATION_PEAK / peak)

    with av.open(output_path, mode="w", format="flac") as output:
        output_stream = output.add_stream("flac", rate=sample_rate, layout=layout)
        output_frame = av.AudioFrame.from_ndarray(
            waveform.movedim(0, 1).reshape(1, -1).float().numpy(),
            format="flt",
            layout=layout,
        )
        output_frame.sample_rate = sample_rate
        output_frame.pts = 0
        output.mux(output_stream.encode(output_frame))
        output.mux(output_stream.encode(None))


def _save_preview_audio_to_output(filename, subfolder, normalize=False):
    if (
        not isinstance(filename, str)
        or not filename.lower().endswith(".flac")
        or os.path.basename(filename) != filename
        or "/" in filename
        or "\\" in filename
    ):
        raise ValueError("Invalid preview audio filename.")
    if not isinstance(subfolder, str) or not isinstance(normalize, bool):
        raise ValueError("Invalid preview audio subfolder.")

    source_name = os.path.join(subfolder, filename) if subfolder else filename
    source_path = folder_paths.get_annotated_filepath(f"{source_name} [temp]")
    output_directory = folder_paths.get_output_directory()

    for _ in range(100):
        output_folder, prefix, counter, output_subfolder, _ = (
            folder_paths.get_save_image_path("audio/stem", output_directory)
        )
        output_filename = f"{prefix}_{counter}.flac"
        output_path = os.path.join(output_folder, output_filename)
        if normalize:
            reserved = False
            saved = False
            try:
                with open(output_path, "xb"):
                    reserved = True
                _normalize_preview_audio(source_path, output_path)
                saved = True
            except FileExistsError:
                if not reserved:
                    continue
                raise
            finally:
                if reserved and not saved and os.path.exists(output_path):
                    try:
                        os.remove(output_path)
                    except OSError:
                        logging.exception(
                            "Failed to remove incomplete normalized preview."
                        )
        else:
            with open(source_path, "rb") as source:
                created = False
                try:
                    with open(output_path, "xb") as destination:
                        created = True
                        shutil.copyfileobj(source, destination)
                except FileExistsError:
                    continue
                except OSError:
                    if created:
                        os.remove(output_path)
                    raise

        return {
            "filename": output_filename,
            "subfolder": output_subfolder,
            "type": "output",
        }

    raise FileExistsError("Could not allocate a unique output audio filename.")


@server.PromptServer.instance.routes.post("/ace_step_extract/save_preview_audio")
async def save_preview_audio(request):
    try:
        payload = json.loads(await request.read())
    except ValueError:
        return web.json_response({"error": "Invalid save request."}, status=400)

    if not isinstance(payload, dict):
        return web.json_response({"error": "Invalid save request."}, status=400)

    filename = payload.get("filename")
    subfolder = payload.get("subfolder", "")
    normalize = payload.get("normalize", False)
    if (
        not isinstance(filename, str)
        or not isinstance(subfolder, str)
        or not isinstance(normalize, bool)
    ):
        return web.json_response({"error": "Invalid preview audio reference."}, status=400)

    try:
        result = await asyncio.to_thread(
            _save_preview_audio_to_output, filename, subfolder, normalize
        )
    except FileNotFoundError:
        return web.json_response(
            {"error": "Preview audio is no longer available. Run the preview again."},
            status=404,
        )
    except ValueError:
        return web.json_response({"error": "Invalid preview audio path."}, status=400)
    except (OSError, RuntimeError, av.error.FFmpegError):
        logging.exception("Failed to save synchronized audio preview.")
        return web.json_response(
            {"error": "Could not save the preview audio."}, status=500
        )

    return web.json_response(result)


def print_audio_level(label, waveform):
    waveform = waveform.detach().float()

    peak = waveform.abs().max().item()
    rms = waveform.square().mean().sqrt().item()

    db_peak = 20 * math.log10(max(peak, 1e-9))
    db_rms = 20 * math.log10(max(rms, 1e-9))

    print(
        f"[ACE AUDIO LEVEL] {label}: "
        f"Peak={db_peak:.2f} dBFS, "
        f"RMS={db_rms:.2f} dBFS"
    )


def diagnose_ace_clip(clip):
    print("[ACE QWEN CLIP DIAGNOSTIC]")

    clip_encoder = getattr(clip, "cond_stage_model", None)
    qwen_encoder = getattr(clip_encoder, "qwen3_06b", None)
    if qwen_encoder is None:
        print("[ACE QWEN CLIP MODEL] Not exposed by the CLIP object.")
    else:
        print("[ACE QWEN CLIP MODEL]", type(qwen_encoder).__name__)

    clip_patcher = getattr(clip, "patcher", None)
    cached_init = getattr(clip_patcher, "cached_patcher_init", None)
    if not isinstance(cached_init, tuple) or len(cached_init) < 2:
        print("[ACE QWEN CLIP FILE] Unknown: cached loader information unavailable.")
        return

    loader = cached_init[0]
    loader_args = cached_init[1]
    if not isinstance(loader_args, (tuple, list)) or not loader_args:
        print("[ACE QWEN CLIP FILE] Unknown: cached loader arguments unavailable.")
        return

    checkpoint_paths = loader_args[0]
    if isinstance(checkpoint_paths, str):
        checkpoint_paths = [checkpoint_paths]
    if not isinstance(checkpoint_paths, (tuple, list)) or not checkpoint_paths:
        print("[ACE QWEN CLIP FILE] Unknown: no checkpoint paths in loader metadata.")
        return

    print(
        "[ACE QWEN CLIP LOADER]",
        getattr(loader, "__name__", type(loader).__name__),
    )
    for path in checkpoint_paths:
        print("[ACE QWEN CLIP FILE]", path)


def diagnose_ace_model(model, model_wrapper, diffusion_model):
    #print("\n" + "=" * 60)
    #print("[ACE MODEL DIAGNOSTIC]")

    #print("Model patcher:", type(model).__name__)
    #print("Model wrapper:", type(model_wrapper).__name__)
    #print("Diffusion model:", type(diffusion_model).__name__)

    # Search ComfyUI's cached loader information for the
    # original checkpoint filename.
    candidates = []

    def collect_strings(value, depth=0):
        if depth > 6:
            return

        if isinstance(value, str):
            if ".safetensors" in value.lower():
                candidates.append(value)

        elif isinstance(value, dict):
            for v in value.values():
                collect_strings(v, depth + 1)

        elif isinstance(value, (tuple, list)):
            for v in value:
                collect_strings(v, depth + 1)

    for obj in (model, model_wrapper, diffusion_model):
        cached = getattr(obj, "cached_patcher_init", None)
        if cached is not None:
            collect_strings(cached)

    candidates = list(dict.fromkeys(candidates))

    #for path in candidates:
    #    print("[ACE MODEL FILE]", path)

    detected = "UNKNOWN"

    for path in candidates:
        name = path.lower()

        if "acestep" not in name and "ace_step" not in name:
            continue

        if "turbo" in name:
            detected = "TURBO"
            break

        if "base" in name:
            detected = "BASE"
            break

        if "sft" in name:
            detected = "SFT"
            break

    #print("[ACE MODEL VARIANT]", detected)

    # if detected == "BASE":
    #     print("[ACE MODEL CHECK] CONFIRMED: ACE-Step BASE model")
    # elif detected == "TURBO":
    #     print("[ACE MODEL CHECK] WARNING: TURBO model detected!")
    # elif detected == "SFT":
    #     print("[ACE MODEL CHECK] WARNING: SFT model detected!")
    # else:
    #     print(
    #         "[ACE MODEL CHECK] UNKNOWN: "
    #         "ComfyUI did not expose a recognisable checkpoint filename."
    #     )

    #print("=" * 60 + "\n")

    return detected

class AceStepExtract:

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "audio": ("AUDIO",),
                "track": (TRACKS, {"default": "vocals"}),
                #"extra_instructions": (
                #    "STRING",
                #    {"default": "", "multiline": True},
                #),
                "steps": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 200,
                    },
                ),
                "cfg": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": 0.0,
                        "max": 30.0,
                        "step": 0.1,
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 1,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                    },
                ),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)

    FUNCTION = "extract"
    CATEGORY = "SBCODE/ACE-Step"

    def extract(
        self,
        model,
        clip,
        vae,
        audio,
        track,
        steps,
        cfg,
        seed,
        #extra_instructions="",
    ):

        print("[ACE-Step Extract] Starting extraction")
        #diagnose_ace_clip(clip)

        # -----------------------------------------------------
        # Validate input audio
        # -----------------------------------------------------

        if not isinstance(audio, dict):
            raise TypeError("Expected ComfyUI AUDIO dictionary.")

        waveform = audio.get("waveform")
        sample_rate = audio.get("sample_rate")

        if waveform is None or sample_rate is None:
            raise ValueError("Source audio is missing waveform or sample rate.")

        if waveform.ndim != 3:
            raise ValueError(
                f"Expected waveform shape [B, C, T]. Received {waveform.shape}"
            )
        if waveform.shape[1] == 0:
            raise ValueError("Source audio must contain at least one channel.")

        if track not in TRACKS:
            raise ValueError(f"Unsupported track: {track}")

        # -----------------------------------------------------
        # Normalize source audio for ACE-Step
        # -----------------------------------------------------

        if waveform.shape[1] == 1:
            waveform = torch.cat((waveform, waveform), dim=1)
        else:
            waveform = waveform[:, :2, :]

        vae_sample_rate = getattr(
            vae,
            "audio_sample_rate",
            48000,
        )

        if sample_rate != vae_sample_rate:
            waveform = comfy.audio.resample(
                waveform,
                sample_rate,
                vae_sample_rate,
            )

        waveform = waveform.clamp(-1.0, 1.0)
        duration = waveform.shape[-1] / vae_sample_rate

        # -----------------------------------------------------
        # Encode original audio with ACE-Step VAE
        # -----------------------------------------------------

        vae_latent_dim = getattr(vae, "latent_dim", None)
        if vae_latent_dim != 1:
            raise ValueError(
                "Tiled ACE-Step encoding requires a 1-D audio VAE "
                f"(received latent_dim={vae_latent_dim!r})."
            )

        #source_latent = vae.encode(waveform.movedim(1, -1))
        source_latent = vae.encode_tiled(
            waveform.movedim(1, -1),
            tile_x=VAE_ENCODE_TILE_SIZE_SAMPLES,
            # The 1-D dispatcher requires tile_y, then discards it.
            tile_y=1,
            overlap=VAE_ENCODE_TILE_OVERLAP_SAMPLES,
        )

        print_audio_level("Original input", waveform)

        source_reconstruction = vae.decode_tiled(
            source_latent,
            tile_x=512,
            tile_y=512,
            overlap=64,
        ).movedim(-1, 1)

        print_audio_level("VAE reconstruction", source_reconstruction)

        if source_latent.ndim != 3 or source_latent.shape[1] != 64:
            raise ValueError(f"Unexpected ACE-Step latent shape: {source_latent.shape}")

        # ACE-Step context uses [B, T, 64].
        source_latent_packed = source_latent.movedim(-1, -2)

        print(
            "[ACE-Step Extract] Source latent:",
            tuple(source_latent.shape),
        )

        # -----------------------------------------------------
        # Create text conditioning
        # -----------------------------------------------------

        instruction = f"Extract the {track.upper()} track from the audio:"
        # if extra_instructions.strip():
        #     instruction = f"{instruction[:-1]}. {extra_instructions}:"
        #     print("[ACE-Step Extract] instructions:", instruction)

        tokens = clip.tokenize(
            "",
            lyrics="",
            duration=duration,
            generate_audio_codes=False,
        )

        dit_tokenizer = getattr(clip.tokenizer, "qwen3_06b", None)
        if dit_tokenizer is None:
            raise RuntimeError(
                "ACE-Step 1.5 CLIP tokenizer does not expose its qwen3_06b tokenizer."
            )
        if not isinstance(tokens, dict) or "qwen3_06b" not in tokens:
            raise RuntimeError(
                "ACE-Step 1.5 CLIP tokenizer returned unexpected conditioning tokens."
            )

        dit_prompt = (
            f"# Instruction\n{instruction}\n\n"
            "# Caption\n\n\n"
            "# Metas\n"
            "- bpm: N/A\n"
            "- timesignature: N/A\n"
            "- keyscale: N/A\n"
            f"- duration: {int(duration)} seconds\n"
            "<|endoftext|>\n"
        )
        tokens["qwen3_06b"] = dit_tokenizer.tokenize_with_weights(
            dit_prompt,
            disable_weights=True,
            duration=duration,
        )

        positive = clip.encode_from_tokens_scheduled(tokens)

        negative = []

        for cond, metadata in positive:
            negative.append(
                [
                    torch.zeros_like(cond),
                    metadata.copy(),
                ]
            )

        # -----------------------------------------------------
        # Clone the model
        # -----------------------------------------------------

        patched_model = model.clone()

        model_wrapper = patched_model.model
        diffusion_model = model_wrapper.diffusion_model
        prepare_condition_patch = "diffusion_model.prepare_condition"
        original_prepare_condition = model.object_patches.get(
            prepare_condition_patch,
            model.object_patches_backup.get(
                prepare_condition_patch,
                diffusion_model.prepare_condition,
            ),
        )

        model_variant = diagnose_ace_model(
            patched_model,
            model_wrapper,
            diffusion_model,
        )

        if model_variant != "BASE":
            raise RuntimeError(
                "ACE-Step Extract requires the BASE model"
            )

        # -----------------------------------------------------
        # Patch prepare_condition for extraction
        # -----------------------------------------------------

        def extract_prepare_condition(
            text_hidden_states,
            text_attention_mask,
            lyric_hidden_states,
            lyric_attention_mask,
            refer_audio_acoustic_hidden_states_packed,
            refer_audio_order_mask,
            src_latents,
            chunk_masks,
            is_covers,
            precomputed_lm_hints_25Hz=None,
            audio_codes=None,
        ):

            # Encode the normal text/reference conditioning.
            encoder_hidden, encoder_mask = diffusion_model.encoder(
                text_hidden_states,
                text_attention_mask,
                lyric_hidden_states,
                lyric_attention_mask,
                refer_audio_acoustic_hidden_states_packed,
                refer_audio_order_mask,
            )

            # Keep the normal ACE-Step hint preparation.
            if precomputed_lm_hints_25Hz is not None:

                lm_hints = precomputed_lm_hints_25Hz

            else:

                if audio_codes is not None:

                    if audio_codes.shape[1] * 5 < src_latents.shape[1]:

                        target_length = math.ceil(src_latents.shape[1] / 5)

                        audio_codes = torch.nn.functional.pad(
                            audio_codes,
                            (
                                0,
                                target_length - audio_codes.shape[1],
                            ),
                            "constant",
                            35847,
                        )

                    lm_hints_5Hz = (
                        diffusion_model.tokenizer.quantizer.get_output_from_indices(
                            audio_codes,
                            dtype=text_hidden_states.dtype,
                        )
                    )

                else:

                    lm_hints_5Hz, _ = diffusion_model.tokenizer.tokenize(
                        refer_audio_acoustic_hidden_states_packed
                    )

                lm_hints = diffusion_model.detokenizer(lm_hints_5Hz)

            lm_hints = lm_hints[:, : src_latents.shape[1], :]

            # -------------------------------------------------
            # IMPORTANT EXTRACTION CHANGE
            #
            # Preserve the original source audio latent.
            # Do not replace it with reference audio.
            # -------------------------------------------------

            extraction_source = source_latent_packed.to(
                device=src_latents.device,
                dtype=src_latents.dtype,
            )

            extraction_source = extraction_source[:, : src_latents.shape[1], :]

            context_latents = torch.cat(
                [
                    extraction_source,
                    chunk_masks.to(extraction_source.dtype),
                ],
                dim=-1,
            )

            return (
                encoder_hidden,
                encoder_mask,
                context_latents,
            )

        # Keep the override on this clone so ComfyUI manages its lifecycle.
        patched_model.add_object_patch(
            prepare_condition_patch,
            extract_prepare_condition,
        )

        # -----------------------------------------------------
        # Create empty diffusion latent
        # -----------------------------------------------------

        latent_length = source_latent.shape[-1]

        latent = torch.zeros(
            (
                source_latent.shape[0],
                64,
                latent_length,
            ),
            device=comfy.model_management.intermediate_device(),
            dtype=comfy.model_management.intermediate_dtype(),
        )

        noise = comfy.sample.prepare_noise(
            latent,
            seed,
        )

        # -----------------------------------------------------
        # Run sampling
        # -----------------------------------------------------

        try:
            samples = comfy.sample.sample(
                patched_model,
                noise,
                steps,
                cfg,
                "euler",
                "simple",
                positive,
                negative,
                latent,
                denoise=1.0,
                seed=seed,
            )
        finally:
            if diffusion_model.prepare_condition is extract_prepare_condition:
                diffusion_model.prepare_condition = original_prepare_condition

            if prepare_condition_patch in model.object_patches:
                patched_model.object_patches[prepare_condition_patch] = (
                    model.object_patches[prepare_condition_patch]
                )
            else:
                patched_model.object_patches.pop(prepare_condition_patch, None)

        print(
            "[ACE DEBUG] Generated latent:",
            tuple(samples.shape),
            "mean:",
            samples.float().mean().item(),
            "std:",
            samples.float().std().item(),
            "max:",
            samples.float().abs().max().item(),
        )

        # -----------------------------------------------------
        # Decode generated audio
        # -----------------------------------------------------

        output_waveform = vae.decode_tiled(
            samples,
            tile_x=512,
            tile_y=512,
            overlap=64,
        ).movedim(-1, 1)

        print_audio_level("Extracted output", output_waveform)

        # Do not apply arbitrary standard-deviation normalisation.
        # Preserve the decoded model output level

        output_sample_rate = getattr(
            vae,
            "audio_sample_rate_output",
            getattr(vae, "audio_sample_rate", 48000),
        )

        result = {
            "waveform": output_waveform,
            "sample_rate": output_sample_rate,
        }

        print("[ACE-Step Extract] Extraction complete")

        return (result,)


class AceStepPreviewAudio:
    """Synchronizes preview playback and optionally peak-normalizes its output."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "normalize": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "preview_audio"
    OUTPUT_NODE = True
    CATEGORY = "SBCODE/Audio"
    DESCRIPTION = (
        "Synchronizes playback across loaded preview nodes with per-track mute "
        "and solo controls. The N toggle peak-normalizes playback, saved FLAC, "
        "and the audio output on the next graph run."
    )

    def preview_audio(self, audio, normalize=False):
        if not isinstance(audio, dict):
            raise TypeError("Expected ComfyUI AUDIO dictionary.")

        waveform = audio.get("waveform")
        sample_rate = audio.get("sample_rate")
        if waveform is None or sample_rate is None:
            raise ValueError("Source audio is missing waveform or sample rate.")
        if waveform.ndim != 3:
            raise ValueError(
                f"Expected waveform shape [B, C, T]. Received {waveform.shape}"
            )
        if waveform.shape[0] == 0 or waveform.shape[1] not in (1, 2):
            raise ValueError("Preview audio must have a batch and one or two channels.")
        if waveform.shape[2] == 0:
            raise ValueError("Preview audio must contain at least one sample.")
        if not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError("Audio sample rate must be a positive integer.")

        output_audio = audio
        if normalize:
            normalized_waveform = waveform.float()
            peak = normalized_waveform.abs().amax(dim=(1, 2), keepdim=True)
            gain = torch.where(
                peak > 0,
                NORMALIZATION_PEAK / peak.clamp_min(
                    torch.finfo(normalized_waveform.dtype).tiny
                ),
                torch.ones_like(peak),
            )
            output_audio = {
                **audio,
                "waveform": normalized_waveform * gain,
            }

        preview = UI.PreviewAudio(output_audio).as_dict()
        return {"ui": preview, "result": (output_audio,)}


class AceStepLoadAudio(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        input_dir = folder_paths.get_input_directory()
        os.makedirs(input_dir, exist_ok=True)
        files = sorted(
            filename
            for filename in os.listdir(input_dir)
            if os.path.isfile(os.path.join(input_dir, filename))
            and os.path.splitext(filename)[1].lower() in SUPPORTED_AUDIO_EXTENSIONS
        )
        return IO.Schema(
            node_id="AceStepLoadAudio",
            display_name="Load Audio (Crop)",
            category="SBCODE/Audio",
            description=(
                "Upload or select an audio file, preview it, and crop it by "
                "start time and duration. A duration of 0 uses the remaining audio. "
                "Also outputs the duration of the resulting audio segment in seconds."
            ),
            inputs=[
                IO.Combo.Input(
                    "audio",
                    options=files,
                    display_name="Audio file",
                    tooltip="Select an audio file or use the upload button below.",
                ),
                IO.Float.Input(
                    "start_time",
                    default=0.0,
                    min=0.0,
                    step=0.1,
                    tooltip="Start position in seconds.",
                ),
                IO.Float.Input(
                    "duration",
                    default=0.0,
                    min=0.0,
                    step=0.1,
                    tooltip="Crop duration in seconds; 0 uses the remaining audio.",
                ),
            ],
            outputs=[
                IO.Audio.Output(display_name="audio"),
                IO.Float.Output(
                    display_name="duration",
                    tooltip="Duration of the resulting audio segment in seconds.",
                ),
            ],
        )

    @classmethod
    def execute(cls, audio: str, start_time: float, duration: float) -> IO.NodeOutput:
        if not isinstance(audio, str) or not audio:
            raise ValueError("Select an audio file.")

        audio_path = folder_paths.get_annotated_filepath(audio)
        if os.path.splitext(audio_path)[1].lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            raise ValueError(
                "Audio file must be an MP3, MP4, WAV, OGG, OPUS, or FLAC file."
            )

        for name, value in (("start_time", start_time), ("duration", duration)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite, non-negative number.")

        waveform, sample_rate = load_audio_file(audio_path)
        if waveform.ndim != 2 or waveform.shape[-1] == 0:
            raise ValueError("Selected file does not contain decodable audio.")
        if not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError("Selected audio has an invalid sample rate.")

        start_sample = round(start_time * sample_rate)
        if start_sample >= waveform.shape[-1]:
            raise ValueError("Start time is beyond the end of the audio.")

        if duration == 0:
            end_sample = waveform.shape[-1]
        else:
            end_sample = min(
                waveform.shape[-1],
                start_sample + round(duration * sample_rate),
            )
        if end_sample <= start_sample:
            raise ValueError("Selected audio segment contains no samples.")

        cropped_waveform = waveform[:, start_sample:end_sample].float().unsqueeze(0)
        cropped_duration = (end_sample - start_sample) / sample_rate
        return IO.NodeOutput(
            {"waveform": cropped_waveform, "sample_rate": sample_rate},
            cropped_duration,
        )

    @classmethod
    def fingerprint_inputs(cls, audio: str, start_time: float, duration: float):
        audio_path = folder_paths.get_annotated_filepath(audio)
        digest = hashlib.sha256()
        with open(audio_path, "rb") as audio_file:
            for chunk in iter(lambda: audio_file.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(repr((start_time, duration)).encode("ascii"))
        return digest.hexdigest()


class AceStepMergeAudio(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        audio_inputs = IO.Autogrow.TemplateNames(
            IO.Audio.Input("audio"),
            names=[f"audio{i}" for i in range(1, 101)],
            min=2,
        )
        return IO.Schema(
            node_id="AceStepMergeAudio",
            display_name="Merge Audio (Multi-Input)",
            search_aliases=["mix audio", "overlay audio", "merge tracks"],
            description=(
                "Overlays up to 100 audio tracks. The first input sets the "
                "output duration; shorter tracks are padded and longer tracks "
                "are trimmed."
            ),
            category="SBCODE/Audio",
            inputs=[
                IO.Autogrow.Input(
                    "audios",
                    template=audio_inputs,
                    tooltip=(
                        "Connect at least two audio inputs. Connecting the last "
                        "slot adds another input, up to 100 total."
                    ),
                ),
                IO.Combo.Input(
                    "merge_method",
                    options=["add", "mean", "subtract", "multiply"],
                    default="add",
                    tooltip=(
                        "The operation applied to the aligned waveforms. Mean "
                        "averages all connected non-empty tracks equally."
                    ),
                ),
            ],
            outputs=[IO.Audio.Output(display_name="audio")],
        )

    @classmethod
    def execute(
        cls,
        audios: IO.Autogrow.Type,
        merge_method: str,
    ) -> IO.NodeOutput:
        audio_values = [
            audio
            for _, audio in sorted(
                audios.items(),
                key=lambda item: int(item[0].rsplit("audio", 1)[-1]),
            )
            if audio is not None
        ]
        if not audio_values:
            return IO.NodeOutput(None)

        if merge_method not in {"add", "mean", "subtract", "multiply"}:
            raise ValueError(f"Unsupported audio merge method: {merge_method}")

        tracks = []
        for index, audio in enumerate(audio_values, start=1):
            if not isinstance(audio, dict):
                raise TypeError(f"Audio input {index} must be an AUDIO dictionary.")

            waveform = audio.get("waveform")
            sample_rate = audio.get("sample_rate")
            if not isinstance(waveform, torch.Tensor):
                raise TypeError(f"Audio input {index} must contain a waveform tensor.")
            if waveform.ndim != 3:
                raise ValueError(
                    f"Audio input {index} must have shape [B, C, T]; "
                    f"received {tuple(waveform.shape)}."
                )
            if not isinstance(sample_rate, int) or sample_rate <= 0:
                raise ValueError(
                    f"Audio input {index} must have a positive integer sample rate."
                )
            tracks.append((waveform, sample_rate, audio))

        if tracks[0][0].shape[-1] == 0:
            return IO.NodeOutput(tracks[0][2])

        tracks = [track for track in tracks if track[0].shape[-1] > 0]
        if len(tracks) == 1:
            return IO.NodeOutput(tracks[0][2])

        output_sample_rate = max(track[1] for track in tracks)
        resampled_waveforms = []
        for index, (waveform, sample_rate, _) in enumerate(tracks, start=1):
            if sample_rate != output_sample_rate:
                logging.info(
                    "Multi-input audio merge: resampling input %s from %sHz to %sHz.",
                    index,
                    sample_rate,
                    output_sample_rate,
                )
                waveform = comfy.audio.resample(
                    waveform,
                    sample_rate,
                    output_sample_rate,
                )
            resampled_waveforms.append(waveform)

        target_length = resampled_waveforms[0].shape[-1]
        aligned_waveforms = [resampled_waveforms[0]]
        for waveform in resampled_waveforms[1:]:
            length = waveform.shape[-1]
            if length > target_length:
                waveform = waveform[..., :target_length]
            elif length < target_length:
                pad_shape = list(waveform.shape)
                pad_shape[-1] = target_length - length
                padding = torch.zeros(
                    pad_shape,
                    dtype=waveform.dtype,
                    device=waveform.device,
                )
                waveform = torch.cat((waveform, padding), dim=-1)
            aligned_waveforms.append(waveform)

        waveform = aligned_waveforms[0]
        for next_waveform in aligned_waveforms[1:]:
            if merge_method in {"add", "mean"}:
                waveform = waveform + next_waveform
            elif merge_method == "subtract":
                waveform = waveform - next_waveform
            else:
                waveform = waveform * next_waveform

        if merge_method == "mean":
            waveform = waveform / len(aligned_waveforms)

        peak = waveform.abs().max()
        if peak > 1.0:
            waveform = waveform / peak

        return IO.NodeOutput(
            {"waveform": waveform, "sample_rate": output_sample_rate}
        )


# -------------------------------------------------------------
# ComfyUI node registration
# -------------------------------------------------------------

NODE_CLASS_MAPPINGS = {
    "AceStepExtract": AceStepExtract,
    "AceStepLoadAudio": AceStepLoadAudio,
    "AceStepPreviewAudio": AceStepPreviewAudio,
    "AceStepMergeAudio": AceStepMergeAudio,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AceStepExtract": "ACE-Step 1.5 Extract",
    "AceStepLoadAudio": "Load Audio (Crop)",
    "AceStepPreviewAudio": "Synchronized Audio Preview",
    "AceStepMergeAudio": "Merge Audio (Multi-Input)",
}

WEB_DIRECTORY = "./web"
