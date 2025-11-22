import os
import requests
import json
import base64
import re
import time
import logging
from typing import Optional, List, Dict, Any
from pathlib import Path
from datetime import datetime

# Load environment variables from a .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    # If python-dotenv isn't installed or import fails, continue — env vars
    # may still be provided by the environment.
    pass

# Centralized config: load from environment once and expose as CONFIG
def _get_env(key, default=None, cast=str):
    val = os.getenv(key)
    if val is None or val == "":
        return default
    try:
        return cast(val)
    except Exception:
        return default

log_level = os.getenv("LOG_LEVEL", "DEBUG").upper()
logging.basicConfig(
    level=getattr(logging, log_level, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

CONFIG = {
    # API key (no default)
    "api_key": _get_env("NANOGPT_API_KEY", None, str),

    # Base URL for the NanoGPT API
    "base_url": _get_env("NANOGPT_BASE_URL", "https://nano-gpt.com/api/v1", str),

    # Model configuration
    "image_model": _get_env("NANOGPT_IMAGE_MODEL", "chroma", str),
    "chat_model": _get_env("NANOGPT_CHAT_MODEL", "llama3.1", str),
    "vision_model": _get_env("NANOGPT_VISION_MODEL", "gpt-4o-mini", str),

    # Image-synthesis sampling/guidance defaults
    "image_strength": _get_env("NANOGPT_IMAGE_STRENGTH", 0.8, float),
    "guidance_scale": _get_env("NANOGPT_GUIDANCE_SCALE", 7.5, float),
    "num_inference_steps": _get_env("NANOGPT_NUM_INFERENCE_STEPS", 30, int),
    # Output directory for generated images
    "output_dir": _get_env("NANOGPT_OUTPUT_DIR", "generated_images", str),
    # Analysis retry behavior
    "analyze_confidence_threshold": _get_env("NANOGPT_ANALYZE_CONFIDENCE_THRESHOLD", 0.75, float),
    "analyze_max_retries": _get_env("NANOGPT_ANALYZE_MAX_RETRIES", 2, int),
}

class NanoGPTImagePipeline:
    def __init__(self, api_key=None, config=None):
        """Initialize pipeline with an API key and optional config dict.

        If `api_key` is not provided, the constructor will try to read it from
        the supplied `config` or the module-level `CONFIG`.
        """
        self.config = config or CONFIG
        self.api_key = api_key or self.config.get("api_key")

        # Validate API key early
        if not self.api_key:
            raise ValueError("API key is required. Set NANOGPT_API_KEY in your environment or pass it to the constructor.")

        # Read config values (no os.getenv calls inside class)
        self.base_url = self.config.get("base_url")
        self.image_model = self.config.get("image_model")
        self.chat_model = self.config.get("chat_model")
        self.vision_model = self.config.get("vision_model")
        self.image_strength = self.config.get("image_strength")
        self.guidance_scale = self.config.get("guidance_scale")
        self.num_inference_steps = self.config.get("num_inference_steps")

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
    
    def enhance_prompt_with_venice(self, user_prompt: str) -> Optional[str]:
        """
        Use venice-uncensored model to enhance the image generation prompt
        """
        logging.getLogger(__name__).info("Enhancing prompt with chat model: %s", self.chat_model)
        
        system_message = """You are a helpful assistant that creates detailed, vivid image generation prompts. 
When given a simple description, expand it into a detailed prompt suitable for image generation models.
Include details about: composition, lighting, style, mood, colors, and specific visual elements.
Keep your response concise but descriptive - just the enhanced prompt, nothing else."""
        
        payload = {
            "model": self.chat_model,
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": f"Create a detailed image generation prompt for: {user_prompt}"}
            ],
            "temperature": 0.7,
            "max_tokens": 1000
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            
            result = response.json()
            enhanced_prompt = result['choices'][0]['message']['content'].strip()
            logging.getLogger(__name__).info("Enhanced prompt: %s", enhanced_prompt)
            return enhanced_prompt
            
        except requests.exceptions.RequestException as e:
            logging.getLogger(__name__).exception("Error calling Venice model: %s", e)
            return None

    def _compute_checks_confidence(self, parsed_checks: List[Dict[str, Any]]) -> tuple[float, List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Given a parsed checks array (list of dicts with keys 'check','result','confidence','evidence'),
        compute an aggregate confidence metric. Returns a tuple: (aggregate_confidence, failed_checks_list)
        Aggregate uses the minimum confidence among checks that are expected true; if any check has result==False,
        it's considered a failure regardless of confidence.
        """
        if not parsed_checks or not isinstance(parsed_checks, list):
            return 0.0, []

        confidences = []
        failed = []
        per_check = []
        for item in parsed_checks:
            try:
                res = item.get('result')
                conf = item.get('confidence')
                if conf is None:
                    conf_val = 0.0
                else:
                    conf_val = float(conf)
            except Exception:
                # malformed item
                res = False
                conf_val = 0.0

            confidences.append(conf_val)
            if not res:
                failed.append(item)
            per_check.append({"check": item.get("check"), "result": res, "confidence": conf_val})

        agg = min(confidences) if confidences else 0.0
        return agg, failed, per_check

    def _extract_json_from_text(self, text: str) -> Optional[Any]:
        """Attempt to extract a JSON array/object from a text blob.

        Strips common Markdown fences and searches for the first JSON array/object.
        Returns parsed JSON or None.
        """
        if not isinstance(text, str):
            return None
        cleaned = text.strip()
        # remove triple-backtick fences if present
        cleaned = re.sub(r"^```[a-zA-Z0-9]*\n", "", cleaned)
        cleaned = re.sub(r"\n```$", "", cleaned)

        # Try to find a JSON block (array or object)
        m = re.search(r"(\[.*\]|\{.*\})", cleaned, re.DOTALL)
        if not m:
            return None
        candidate = m.group(1)
        try:
            return json.loads(candidate)
        except Exception:
            return None

    def _evaluate_checks(self, parsed_checks, threshold=0.75):
        """
        Evaluate parsed checks against a confidence threshold.
        Returns a dict with:
          - all_confident: True if every check has confidence >= threshold
          - low_confidence_checks: list of checks with confidence < threshold
          - failing_checks: list of checks where result == False
          - per_check: normalized list of per-check info
        """
        if not parsed_checks or not isinstance(parsed_checks, list):
            return {"all_confident": False, "low_confidence_checks": [], "failing_checks": [], "per_check": []}

        low = []
        failing = []
        per_check = []
        for item in parsed_checks:
            try:
                res = item.get('result')
                conf = item.get('confidence')
                conf_val = float(conf) if conf is not None else 0.0
            except Exception:
                res = False
                conf_val = 0.0

            per = {"check": item.get('check'), "result": res, "confidence": conf_val, "evidence": item.get('evidence')}
            per_check.append(per)
            if conf_val < float(threshold):
                low.append(per)
            if not res:
                failing.append(per)

        all_confident = len(low) == 0
        return {"all_confident": all_confident, "low_confidence_checks": low, "failing_checks": failing, "per_check": per_check}

    def _refine_prompt_for_failed_checks(self, enhanced_prompt: str, analysis_text: str, failed_checks: List[Dict[str, Any]]) -> str:
        """
        Ask the chat model to produce a refined/enhanced image prompt that addresses
        the failures reported in `failed_checks` using context from `analysis_text` and
        the current `enhanced_prompt`. Returns a new prompt string (or the original
        enhanced_prompt if refinement fails).
        """
        logging.getLogger(__name__).info("Refining prompt based on analysis to address failed checks...")

        # Build the instruction for prompt refinement
        system_message = (
            "You are an assistant that rewrites image generation prompts. Given the current prompt and "
            "feedback from an image analysis step (what went wrong or what was missing), produce a concise, "
            "improved image generation prompt that will help the image model produce results satisfying the checks. "
            "Do not include commentary — return only the improved prompt."
        )

        failed_list_text = "\n".join([f"- {f.get('check', str(f))}" for f in failed_checks]) if failed_checks else ""

        user_message = (
            f"Current prompt:\n{enhanced_prompt}\n\n"
            f"Analysis feedback:\n{analysis_text}\n\n"
            f"Failed checks to address:\n{failed_list_text}\n\n"
            "Please rewrite the Current prompt to address the failed checks and analysis feedback. "
            "Keep it concise, include explicit color/positioning/object detail needed to satisfy checks."
        )

        payload = {
            "model": self.chat_model,
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message}
            ],
            "temperature": 0.6,
            "max_tokens": 400
        }

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            result = response.json()
            refined = result['choices'][0]['message']['content'].strip()
            logging.getLogger(__name__).info("Prompt refined: %s", refined)
            return refined
        except Exception as e:
            logging.getLogger(__name__).exception("Could not refine prompt: %s. Using previous prompt.", e)
            return enhanced_prompt
    
    def generate_image(self, prompt, image_model=None, strength=None, guidance_scale=None, num_inference_steps=None):
        """
        Generate image using the enhanced prompt.

        Parameters:
        - prompt: str
        - image_model: str (overrides configured model)
        - strength: float (0..1) - optional, overrides configured `image_strength`
        - guidance_scale: float - optional, overrides configured `guidance_scale`
        - num_inference_steps: int - optional, overrides configured `num_inference_steps`

        If any of the sampling/guidance params are not provided, the configured
        defaults (from env or code) will be used.
        """
        image_model = image_model or self.image_model
        strength = strength if strength is not None else self.image_strength
        guidance_scale = guidance_scale if guidance_scale is not None else self.guidance_scale
        num_inference_steps = num_inference_steps if num_inference_steps is not None else self.num_inference_steps

        logging.getLogger(__name__).info("Generating image with %s (strength=%s, guidance_scale=%s, steps=%s)", image_model, strength, guidance_scale, num_inference_steps)

        payload = {
            "model": image_model,
            "prompt": prompt,
            "n": 1,
            "size": "1024x1024"
        }

        # Add optional sampling/guidance params when present
        if strength is not None:
            payload["strength"] = float(strength)
        if guidance_scale is not None:
            payload["guidance_scale"] = float(guidance_scale)
        if num_inference_steps is not None:
            payload["num_inference_steps"] = int(num_inference_steps)
        
        try:
            response = requests.post(
                f"{self.base_url}/images/generations",
                headers=self.headers,
                json=payload,
                timeout=300
            )
            response.raise_for_status()
            
            result = response.json()
            # The API may return a direct URL or a base64 payload in `b64_json`.
            first = None
            if isinstance(result, dict):
                data = result.get('data')
                if data and isinstance(data, list):
                    first = data[0]

            image_ref = None
            if first is None:
                # Fallback: try to find expected fields directly
                if isinstance(result, dict) and 'b64_json' in result:
                    b64 = result.get('b64_json')
                    image_ref = f"data:image/png;base64,{b64}"
                else:
                    print("❌ Unexpected image generation response shape")
                    return None
            else:
                # If API returns a url field, use it; otherwise if it returns base64, construct a data URI
                if 'url' in first:
                    image_ref = first.get('url')
                elif 'b64_json' in first:
                    b64 = first.get('b64_json')
                    image_ref = f"data:image/png;base64,{b64}"
                else:
                    # Last resort: stringify the first element
                    try:
                        image_ref = json.dumps(first)
                    except Exception:
                        print("❌ Could not parse image generation response")
                        return None

            logging.getLogger(__name__).info("Image generated successfully")
            return image_ref
            
        except requests.exceptions.RequestException as e:
            logging.getLogger(__name__).exception("Error generating image: %s", e)
            return None
    
    def download_image(self, image_url, output_dir=None):
        """
        Download the generated image
        """
        logging.getLogger(__name__).info("Downloading image...")
        # Determine output dir from parameter or config
        output_dir = output_dir or self.config.get("output_dir", "generated_images")
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        try:
            # Support both remote URLs and data URIs containing base64 payloads.
            if isinstance(image_url, str) and image_url.startswith('data:'):
                # data URI like: data:image/png;base64,<b64data>
                try:
                    header, b64data = image_url.split(',', 1)
                except ValueError:
                    print("❌ Invalid data URI for image")
                    return None
                image_bytes = base64.b64decode(b64data)
            else:
                response = requests.get(image_url, timeout=30)
                response.raise_for_status()
                image_bytes = response.content

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = Path(output_dir) / f"image_{timestamp}.png"

            with open(filename, 'wb') as f:
                f.write(image_bytes)

            logging.getLogger(__name__).info("Image saved to: %s", filename)
            return str(filename)
        except Exception as e:
            logging.getLogger(__name__).exception("Error downloading image: %s", e)
            return None
    
    def analyze_image(self, image_path: str, checks: Optional[List[str]] = None) -> Any:
        """
        Analyze the generated image using a vision model.

        Parameters:
        - image_path: path to the image file
        - checks: optional list of textual checks (e.g. ["girl has a green dress", "dress is on the table"]).

        If `checks` is provided, the model will be asked to evaluate each check
        and return a JSON object with boolean results, confidence (if available),
        and brief evidence/explanation for each check. If the model doesn't
        produce JSON, the raw text response is returned.
        """
        logging.getLogger(__name__).info("Analyzing image content: %s", image_path)

        # Read and encode image
        with open(image_path, 'rb') as f:
            image_data = base64.b64encode(f.read()).decode('utf-8')

        # Build the instruction for the vision/chat model
        describe_instruction = (
            "Describe what you see in this image in detail. Include objects, people, setting, colors, mood, and any notable elements."
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": describe_instruction},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}}
                ]
            }
        ]

        # If checks are provided, add a second user message asking for structured JSON
        if checks:
            # Normalize checks to a list of strings
            if isinstance(checks, str):
                checks = [checks]

            checks_list_text = "\n".join([f"- {c}" for c in checks])

            json_instruction = (
                "Now, evaluate the following checks against the image. "
                "For each check return an object with the fields: 'check' (string), 'result' (true/false), "
                "'confidence' (0.0-1.0 if you can estimate, otherwise null), and 'evidence' (one-sentence justification). "
                "Return a single valid JSON array of objects, and nothing else.\n\n"
                "Checks:\n" + checks_list_text
            )

            messages.append({"role": "user", "content": [{"type": "text", "text": json_instruction}]})

        payload = {
            "model": self.vision_model,
            "messages": messages,
            "max_tokens": 600
        }

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=60
            )
            response.raise_for_status()

            result = response.json()
            analysis = result['choices'][0]['message'].get('content')

            # Try to parse JSON if checks were requested
            if checks:
                parsed = None
                if isinstance(analysis, str):
                    parsed = self._extract_json_from_text(analysis)
                else:
                    parsed = analysis

                if parsed is not None:
                    logging.getLogger(__name__).info("Structured analysis parsed successfully")
                    return parsed
                # fallback
                logging.getLogger(__name__).warning("Could not parse structured JSON from model; returning raw text analysis")
                logging.getLogger(__name__).debug("Raw analysis: %s", analysis)
                return analysis

            # No checks requested — return the free-text analysis
            logging.getLogger(__name__).info("Analysis complete")
            logging.getLogger(__name__).debug("Analysis content: %s", analysis)
            return analysis

        except requests.exceptions.RequestException as e:
            print(f"❌ Error analyzing image: {e}")
            return None
    
    def run_pipeline(self, user_input: str, image_model: Optional[str] = None, analyze_checks: Optional[List[str]] = None, analyze_confidence_threshold: Optional[float] = None, max_analyze_retries: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """
        Run the complete pipeline: enhance prompt -> generate image -> analyze
        """
        print("=" * 60)
        print(f"🚀 Starting Image Generation Pipeline")
        print(f"Input: {user_input}")
        print("=" * 60 + "\n")
        
        # Step 1: Enhance prompt
        enhanced_prompt = self.enhance_prompt_with_venice(user_input)
        if not enhanced_prompt:
            return None

        # Determine thresholds/retries from parameters or config
        threshold = analyze_confidence_threshold if analyze_confidence_threshold is not None else self.config.get("analyze_confidence_threshold")
        max_retries = max_analyze_retries if max_analyze_retries is not None else self.config.get("analyze_max_retries")

        # separator after enhancement
        logging.getLogger(__name__).info("Starting generation/analysis attempts")

        final_result = None
        # Use a bounded retry loop with exponential backoff
        max_retries = int(max_retries) if max_retries is not None else int(self.config.get("analyze_max_retries", 2))
        threshold = float(threshold)
        for attempt in range(1, max_retries + 2):
            logging.getLogger(__name__).info("Attempt %d / %d", attempt, max_retries + 1)

            # Step 2: Generate image
            image_url = self.generate_image(enhanced_prompt, image_model)
            if not image_url:
                print("❌ Image generation failed — aborting pipeline.")
                return None
            logging.getLogger(__name__).info("Generation complete; proceeding to download")

            # Step 3: Download image
            image_path = self.download_image(image_url)
            if not image_path:
                print("❌ Image download failed — aborting pipeline.")
                return None
            logging.getLogger(__name__).info("Download complete; proceeding to analysis")

            # Step 4: Analyze image (pass through any requested checks)
            analysis = self.analyze_image(image_path, checks=analyze_checks)
            logging.getLogger(__name__).info("Analysis complete for this attempt")

            # If no checks requested, accept the first analysis and finish
            if not analyze_checks:
                final_result = {
                    "original_prompt": user_input,
                    "enhanced_prompt": enhanced_prompt,
                    "image_url": image_url,
                    "image_path": image_path,
                    "analysis": analysis
                }
                break

            # If analysis returned parsed structured checks (list), compute confidence
            eval_info = None
            if isinstance(analysis, list):
                eval_info = self._evaluate_checks(analysis, threshold=threshold)
                agg_confidence = min([p['confidence'] for p in eval_info['per_check']]) if eval_info['per_check'] else 0.0
                logging.getLogger(__name__).info("Min per-check confidence: %s — failing checks: %d — low-confidence checks: %d", agg_confidence, len(eval_info['failing_checks']), len(eval_info['low_confidence_checks']))
            else:
                # analysis is raw text or None — treat as low-confidence and try to refine prompt
                logging.getLogger(__name__).warning("Analysis was not structured; treating as low-confidence for refinement.")

            # Determine if success: require all checks to be confident AND none failing
            if isinstance(analysis, list) and eval_info and eval_info['all_confident'] and len(eval_info['failing_checks']) == 0:
                logging.getLogger(__name__).info("All checks passed with sufficient confidence. Accepting results.")
                final_result = {
                    "original_prompt": user_input,
                    "enhanced_prompt": enhanced_prompt,
                    "image_url": image_url,
                    "image_path": image_path,
                    "analysis": analysis,
                    "evaluation": eval_info
                }
                break

            # If we reached max retries, accept final result (best-effort)
            if attempt > max_retries:
                logging.getLogger(__name__).warning("Reached max retries — returning last analysis result (may not meet threshold).")
                final_result = {
                    "original_prompt": user_input,
                    "enhanced_prompt": enhanced_prompt,
                    "image_url": image_url,
                    "image_path": image_path,
                    "analysis": analysis
                }
                break

            # Otherwise, refine the prompt using analysis and failed checks and try again
            if isinstance(analysis, list):
                analysis_text = json.dumps(analysis)
            else:
                analysis_text = str(analysis)

            failed_for_refinement = eval_info['failing_checks'] if eval_info else []
            enhanced_prompt = self._refine_prompt_for_failed_checks(enhanced_prompt, analysis_text, failed_for_refinement)
            # backoff before next retry (avoid hammering the API)
            sleep_seconds = min(2 ** (attempt - 1), 10)
            logging.getLogger(__name__).info("Waiting %s seconds before retrying...", sleep_seconds)
            time.sleep(sleep_seconds)

        print("=" * 60)
        print("✨ Pipeline Complete!")
        print("=" * 60)

        return final_result


# Example usage
if __name__ == "__main__":
    # Use API key from centralized CONFIG if available
    API_KEY = CONFIG.get("api_key")

    if not API_KEY:
        print("⚠️  No API key found. Set `NANOGPT_API_KEY` in your environment or .env file.")
        print("Create a .env with: NANOGPT_API_KEY=your_real_api_key_here")
        raise SystemExit(1)

    # Create pipeline instance with centralized CONFIG
    pipeline = NanoGPTImagePipeline(API_KEY, config=CONFIG)

    # Run with your example and pass analysis checks from main
    user_input = "in 1940s woman in a red dress dancing in a field of sunflowers"
    # Example checks that the caller may provide from 'main' or other code
    analysis_checks = [
        "the woman is wearing a red dress",
        "there are sunflowers in the field",
        "the setting is outdoors during daytime",
        "the woman is dancing"
    ]

    # Optionally tune threshold and retries (or use env/config defaults)
    result = pipeline.run_pipeline(
        user_input,
        analyze_checks=analysis_checks,
        analyze_confidence_threshold=0.7,
        max_analyze_retries=10
    )

    if result:
        print("\n📋 Summary:")
        print(f"Original: {result['original_prompt']}")
        print(f"Enhanced: {result['enhanced_prompt']}")
        print(f"Image saved: {result['image_path']}")
