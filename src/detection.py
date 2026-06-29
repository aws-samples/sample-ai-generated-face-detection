"""Detection pipeline orchestrator.

Layer 1 (C2PA provenance via ``provenance.py``) + Layer 2 (SageMaker ML).
Supports single image and batch (up to 100, concurrency 10).
"""

from __future__ import annotations

import asyncio
import io
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from PIL import Image

from src.alerts import Alert, AlertPublisher
from src.aws_clients import AWSClientsFactory
from src.config import Config
from src.exceptions import DetectionError, PipelineException, ValidationError
from src.exif import extract_exif
from src.logger import get_logger
from src.provenance import ProvenanceVerifier
from src.rate_limit import RateLimiter
from src.storage import StorageManager
from src.utils import (
    retry_with_backoff,
    validate_image_dimensions,
    validate_image_format,
    validate_image_size,
)

logger = get_logger(__name__)


BATCH_MAX_SIZE = 100
BATCH_CONCURRENCY = 10


@dataclass
class Layer1Result:
    provenance_valid: bool
    signature_verified: bool
    c2pa_claim: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Layer2Result:
    probability_score: float
    classification: str  # "AI_GENERATED" | "UNCERTAIN" | "NATURAL"
    # Per-model probabilities when an ensemble is used. Keys are endpoint names.
    model_scores: Optional[Dict[str, float]] = None
    # Which combination rule produced probability_score ("primary_only",
    # "max", "mean", "agree", "disagree").
    combine_strategy: Optional[str] = None
    # Agent-path only (populated when USE_AGENT=true). Legacy SageMaker
    # path leaves these None so the existing response shape is preserved.
    evidence: Optional[List[str]] = None
    signals_consulted: Optional[List[Dict[str, Any]]] = None
    reasoning: Optional[str] = None
    model_ids_used: Optional[List[str]] = None
    # Phase A/B/C composite-detection output (Req 17.5). Always emitted
    # by the agent path (even when no composite signals were detected —
    # Req 17.6), always None on the legacy SageMaker path. Shape:
    # ``{has_composite_elements: bool, regions: [{label, ai_likelihood,
    # rationale, analyzed_by, bbox?}, ...], layers_consulted: [str]}``.
    composite_analysis: Optional[Dict[str, Any]] = None
    # Face-swap composite signal (May 2026). Pre-computed by the
    # combiner so the UI can render the "real photo with an AI-
    # generated face" verdict without needing access to internal
    # cascade thresholds. Always emitted by the agent path; None
    # on the legacy SageMaker path. Shape:
    # ``{has_ai_face_with_real_context: bool, face_forensics_ai_score: float,
    # face_count: int, vision_mean: float, pixel_score: float}``.
    composite_signal: Optional[Dict[str, Any]] = None
    # Req 20 — Rekognition RecognizeCelebrities matches. Always a
    # list on the agent path (possibly empty). ``None`` on the
    # legacy SageMaker path so the existing response shape is
    # preserved.
    celebrities: Optional[List[Dict[str, Any]]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DetectionResponse:
    image_id: str
    detection_timestamp: datetime
    layer1_result: Layer1Result
    layer2_result: Layer2Result
    overall_confidence: float
    recommendation: str  # "ACCEPT" | "REVIEW" | "REJECT"
    request_id: str
    error_status: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_id": self.image_id,
            "detection_timestamp": self.detection_timestamp.isoformat(),
            "layer1_result": self.layer1_result.to_dict(),
            "layer2_result": self.layer2_result.to_dict(),
            "overall_confidence": self.overall_confidence,
            "recommendation": self.recommendation,
            "request_id": self.request_id,
            "error_status": self.error_status,
        }


class DetectionPipeline:
    def __init__(self) -> None:
        self._sagemaker = AWSClientsFactory.get_sagemaker_runtime_client()
        self._storage = StorageManager()
        self._provenance = ProvenanceVerifier()
        self._alerts = AlertPublisher()
        self._rate_limiter = RateLimiter()

    # ---- single ----
    async def detect_image(
        self,
        s3_bucket: str,
        s3_key: str,
        image_id: Optional[str],
        tenant_id: str,
        request_id: str,
        force_fresh: bool = False,  # accepted for API parity with the agent path; legacy has no cache to bypass
        deep_analysis: bool = False,  # accepted for API parity with the agent path; legacy has no vision layer to force
    ) -> DetectionResponse:
        detection_timestamp = datetime.utcnow()
        s3_uri = f"s3://{s3_bucket}/{s3_key}"
        effective_image_id = image_id or s3_key.rsplit("/", 1)[-1].split(".")[0]

        logger.info(
            "Starting image detection",
            extra={
                "request_id": request_id,
                "image_id": effective_image_id,
                "tenant_id": tenant_id,
            },
        )

        try:
            image = await self._storage.retrieve_image(s3_uri, tenant_id, request_id)
            self._validate_image(image, effective_image_id)

            # ---- Req 41.1 / 41.2: EXIF fast-path -----------------------
            # Cheap, local, ~10ms. If the image carries a full "recent
            # EXIF" fingerprint we classify NATURAL and skip C2PA + the
            # SageMaker ensemble entirely. ``_layer1`` is *not* called
            # here so its SIGNATURE_VERIFICATION_FAILED alert can't fire
            # for a request we've already decided on cheaper evidence.
            exif_info = extract_exif(image)
            if exif_info.is_recent_exif:
                gps_note = "GPS present" if exif_info.gps_present else "GPS absent"
                evidence = [
                    f"EXIF fast-path: {exif_info.make}/{exif_info.model}, "
                    f"{gps_note}, age {exif_info.age_days}d"
                ]
                layer1_placeholder = Layer1Result(
                    provenance_valid=False,
                    signature_verified=False,
                    c2pa_claim=None,
                )
                layer2_fast = Layer2Result(
                    probability_score=0.05,
                    classification="NATURAL",
                    evidence=evidence,
                )
                response = DetectionResponse(
                    image_id=effective_image_id,
                    detection_timestamp=detection_timestamp,
                    layer1_result=layer1_placeholder,
                    layer2_result=layer2_fast,
                    overall_confidence=0.95,
                    recommendation="ACCEPT",
                    request_id=request_id,
                )
                await self._persist_detection(
                    response,
                    alert_published=False,
                    tenant_id=tenant_id,
                    request_id=request_id,
                )
                logger.info(
                    "Detection short-circuited via EXIF fast-path",
                    extra={
                        "request_id": request_id,
                        "image_id": effective_image_id,
                        "tenant_id": tenant_id,
                    },
                )
                return response

            # ---- Req 41.3 / 41.4: C2PA fast-path -----------------------
            # EXIF didn't decide; consult provenance before the ensemble.
            # ``_layer1`` also publishes the SIGNATURE_VERIFICATION_FAILED
            # alert when appropriate — we rely on that existing behaviour
            # and don't duplicate it below.
            layer1 = await self._layer1(image, effective_image_id, s3_uri, tenant_id, request_id)

            if (
                layer1.provenance_valid
                and layer1.signature_verified
                and _is_ai_claim(layer1.c2pa_claim)
            ):
                evidence = ["C2PA fast-path: valid signature, AI claim asserted"]
                layer2_fast = Layer2Result(
                    probability_score=0.98,
                    classification="AI_GENERATED",
                    evidence=evidence,
                )
                alert_published = False
                # 0.98 > ALERT_THRESHOLD (0.85) always, so this always fires.
                if layer2_fast.probability_score > Config.ALERT_THRESHOLD:
                    alert_published = self._alerts.publish(
                        Alert(
                            image_id=effective_image_id,
                            s3_uri=s3_uri,
                            alert_type="HIGH_CONFIDENCE_AI_GENERATED",
                            probability_score=layer2_fast.probability_score,
                            tenant_id=tenant_id,
                        ),
                        request_id=request_id,
                    )
                response = DetectionResponse(
                    image_id=effective_image_id,
                    detection_timestamp=detection_timestamp,
                    layer1_result=layer1,
                    layer2_result=layer2_fast,
                    overall_confidence=0.98,
                    recommendation="REJECT",
                    request_id=request_id,
                )
                await self._persist_detection(
                    response,
                    alert_published=alert_published,
                    tenant_id=tenant_id,
                    request_id=request_id,
                )
                logger.info(
                    "Detection short-circuited via C2PA fast-path",
                    extra={
                        "request_id": request_id,
                        "image_id": effective_image_id,
                        "tenant_id": tenant_id,
                    },
                )
                return response

            # ---- Req 41.5: fall through to the existing ensemble -------
            layer2: Layer2Result
            if layer1.provenance_valid and layer1.signature_verified:
                # C2PA was valid but did NOT assert AI generation — trust
                # it as a strong natural signal (existing behaviour).
                layer2 = Layer2Result(
                    probability_score=0.05,
                    classification="NATURAL",
                )
            else:
                self._rate_limiter.check("sagemaker", tenant_id, request_id)
                layer2 = await self._layer2(image, effective_image_id, request_id)

            overall_confidence, recommendation = _combine(layer1, layer2)

            alert_published = False
            if layer2.probability_score > Config.ALERT_THRESHOLD:
                alert_published = self._alerts.publish(
                    Alert(
                        image_id=effective_image_id,
                        s3_uri=s3_uri,
                        alert_type="HIGH_CONFIDENCE_AI_GENERATED",
                        probability_score=layer2.probability_score,
                        tenant_id=tenant_id,
                    ),
                    request_id=request_id,
                )

            response = DetectionResponse(
                image_id=effective_image_id,
                detection_timestamp=detection_timestamp,
                layer1_result=layer1,
                layer2_result=layer2,
                overall_confidence=overall_confidence,
                recommendation=recommendation,
                request_id=request_id,
            )

            await self._persist_detection(
                response,
                alert_published=alert_published,
                tenant_id=tenant_id,
                request_id=request_id,
            )

            logger.info(
                f"Detection completed classification={layer2.classification}",
                extra={
                    "request_id": request_id,
                    "image_id": effective_image_id,
                    "tenant_id": tenant_id,
                },
            )
            return response

        except PipelineException:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error(
                f"Image detection failed: {exc}",
                extra={
                    "request_id": request_id,
                    "image_id": effective_image_id,
                    "tenant_id": tenant_id,
                },
            )
            raise DetectionError(f"Image detection failed: {exc}") from exc

    # ---- batch ----
    async def detect_batch(
        self,
        images: List[Dict[str, str]],
        tenant_id: str,
        request_id: str,
    ) -> List[DetectionResponse]:
        if not images:
            raise ValidationError("images list cannot be empty", field="images")
        if len(images) > BATCH_MAX_SIZE:
            raise ValidationError(
                f"Batch size {len(images)} exceeds maximum {BATCH_MAX_SIZE}",
                field="images",
            )

        sem = asyncio.Semaphore(BATCH_CONCURRENCY)

        async def _one(item: Dict[str, str], idx: int) -> DetectionResponse:
            async with sem:
                try:
                    return await self.detect_image(
                        s3_bucket=item["s3_bucket"],
                        s3_key=item["s3_key"],
                        image_id=item.get("image_id"),
                        tenant_id=tenant_id,
                        request_id=f"{request_id}.{idx}",
                    )
                except Exception as exc:  # noqa: BLE001 - partial failures allowed
                    logger.warning(
                        f"Batch item {idx} failed: {exc}",
                        extra={"request_id": request_id, "tenant_id": tenant_id},
                    )
                    return DetectionResponse(
                        image_id=item.get("image_id", f"batch-{idx}"),
                        detection_timestamp=datetime.utcnow(),
                        layer1_result=Layer1Result(False, False, None),
                        layer2_result=Layer2Result(0.0, "UNCERTAIN"),
                        overall_confidence=0.0,
                        recommendation="REVIEW",
                        request_id=f"{request_id}.{idx}",
                        error_status=str(exc),
                    )

        return await asyncio.gather(*[_one(it, i) for i, it in enumerate(images)])

    # ---- layers ----
    async def _persist_detection(
        self,
        response: DetectionResponse,
        *,
        alert_published: bool,
        tenant_id: str,
        request_id: str,
    ) -> None:
        """Persist a detection response to DynamoDB (Req 41.8).

        Extracted so the EXIF fast-path, C2PA fast-path, and the ensemble
        path all write exactly one row per request with the chosen
        classification + probability, regardless of which branch decided.
        Persistence failures are downgraded to a warning so a DDB outage
        never masks an otherwise-good detection response.
        """
        persisted = {
            **response.to_dict(),
            "alert_published": alert_published,
        }
        try:
            await self._storage.store_detection_result(
                response.image_id, persisted, tenant_id, request_id
            )
        except Exception as exc:  # noqa: BLE001 - best effort
            logger.warning(
                f"Failed to persist detection result: {exc}",
                extra={"request_id": request_id, "image_id": response.image_id},
            )

    async def _layer1(
        self,
        image: Image.Image,
        image_id: str,
        s3_uri: str,
        tenant_id: str,
        request_id: str,
    ) -> Layer1Result:
        result = await self._provenance.verify_provenance(image, request_id)
        if result.has_metadata and not result.signature_valid:
            # Publish alert per Req 15.2 even though we still proceed to Layer 2
            self._alerts.publish(
                Alert(
                    image_id=image_id,
                    s3_uri=s3_uri,
                    alert_type="SIGNATURE_VERIFICATION_FAILED",
                    tenant_id=tenant_id,
                    extra={"error": result.error or ""},
                ),
                request_id=request_id,
            )

        claim: Optional[str] = None
        if result.ai_generated_claim:
            claim = "AI Generated"
        return Layer1Result(
            provenance_valid=result.has_metadata and result.signature_valid,
            signature_verified=result.signature_valid,
            c2pa_claim=claim,
        )

    @retry_with_backoff(max_retries=2, base_delay=1, max_delay=4)
    def _invoke_endpoint(self, endpoint_name: str, image_bytes: bytes) -> Dict[str, Any]:
        response = self._sagemaker.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType="application/x-image",
            Accept="application/json",
            Body=image_bytes,
        )
        payload = json.loads(response["Body"].read())
        # HuggingFace DLC wraps JSON output as [json_string, content_type].
        # Unwrap to the inner dict so downstream .get() calls work.
        if isinstance(payload, list) and payload and isinstance(payload[0], str):
            payload = json.loads(payload[0])
        if not isinstance(payload, dict):
            raise DetectionError(
                f"Unexpected SageMaker response shape from {endpoint_name}: "
                f"{type(payload).__name__}"
            )
        return payload

    async def _layer2(
        self, image: Image.Image, image_id: str, request_id: str
    ) -> Layer2Result:
        # Downscale to fit SageMaker Serverless 6MB payload limit while
        # keeping far more resolution than the model's 224x224 input.
        encode_image = image
        if max(image.size) > 1024:
            encode_image = image.copy()
            encode_image.thumbnail((1024, 1024))
        buf = io.BytesIO()
        encode_image.save(buf, format="PNG", optimize=True)
        image_bytes = buf.getvalue()

        endpoints: List[str] = [Config.SAGEMAKER_ENDPOINT_NAME]
        if Config.SAGEMAKER_ENDPOINT_NAME_2:
            endpoints.append(Config.SAGEMAKER_ENDPOINT_NAME_2)

        # Invoke all configured endpoints in parallel. Each goes in its own
        # thread so the synchronous boto3 client doesn't block.
        loop = asyncio.get_event_loop()
        tasks = [
            loop.run_in_executor(None, self._invoke_endpoint, ep, image_bytes)
            for ep in endpoints
        ]
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        model_scores: Dict[str, float] = {}
        for ep, result in zip(endpoints, raw_results):
            if isinstance(result, Exception):
                logger.warning(
                    f"Detector {ep} failed: {result}",
                    extra={"request_id": request_id, "image_id": image_id},
                )
                continue
            prob = result.get("ai_generated_probability")
            if prob is None:
                continue
            model_scores[ep] = float(prob)

        if not model_scores:
            # All endpoints failed — graceful degradation per Req 24.3.
            logger.error(
                "All SageMaker detectors failed, returning UNCERTAIN",
                extra={"request_id": request_id, "image_id": image_id},
            )
            return Layer2Result(
                probability_score=0.5,
                classification="UNCERTAIN",
                model_scores={},
                combine_strategy="all_failed",
            )

        combined_prob, strategy = _combine_detector_scores(model_scores)
        classification = _classify(combined_prob)

        logger.info(
            f"Layer 2 scores={model_scores} combined={combined_prob:.3f} "
            f"strategy={strategy} class={classification}",
            extra={"request_id": request_id, "image_id": image_id},
        )
        return Layer2Result(
            probability_score=combined_prob,
            classification=classification,
            model_scores=model_scores,
            combine_strategy=strategy,
        )

    # ---- validation ----
    def _validate_image(self, image: Image.Image, image_id: str) -> None:
        fmt = (image.format or "").upper() or "PNG"
        if not validate_image_format(fmt, Config.SUPPORTED_IMAGE_FORMATS):
            raise ValidationError(
                f"Unsupported image format: {fmt}",
                field="image_format",
                details={"supported": Config.SUPPORTED_IMAGE_FORMATS},
            )
        width, height = image.size
        if not validate_image_dimensions(width, height, Config.MAX_IMAGE_DIMENSIONS):
            raise ValidationError(
                f"Image dimensions {width}x{height} exceed maximum "
                f"{Config.MAX_IMAGE_DIMENSIONS}x{Config.MAX_IMAGE_DIMENSIONS}",
                field="image_dimensions",
            )
        # Quick size estimate
        buf = io.BytesIO()
        image.save(buf, format=fmt if fmt in {"PNG", "JPEG"} else "PNG")
        size_bytes = buf.tell()
        if not validate_image_size(size_bytes, Config.MAX_IMAGE_SIZE_MB):
            err = ValidationError(
                f"Image size {size_bytes // (1024 * 1024)}MB exceeds maximum "
                f"{Config.MAX_IMAGE_SIZE_MB}MB",
                field="image_size",
            )
            err.http_status = 413
            raise err


def _combine(layer1: Layer1Result, layer2: Layer2Result) -> tuple[float, str]:
    if layer1.provenance_valid and layer1.signature_verified:
        confidence = 0.95
        recommendation = "REJECT" if _is_ai_claim(layer1.c2pa_claim) else "ACCEPT"
        return confidence, recommendation

    confidence = layer2.probability_score
    if layer2.classification == "AI_GENERATED":
        recommendation = "REJECT"
    elif layer2.classification == "UNCERTAIN":
        recommendation = "REVIEW"
    else:
        recommendation = "ACCEPT"
    return confidence, recommendation


def _is_ai_claim(claim: Optional[str]) -> bool:
    return bool(claim) and "ai" in claim.lower()


def _classify(prob: float) -> str:
    if prob > Config.AI_GENERATED_THRESHOLD:
        return "AI_GENERATED"
    if prob >= Config.UNCERTAIN_THRESHOLD_LOW:
        return "UNCERTAIN"
    return "NATURAL"


def _combine_detector_scores(scores: Dict[str, float]) -> tuple[float, str]:
    """Combine multiple per-model probabilities into one.

    Rules (in order):
      1. Only one score → return it (``primary_only``).
      2. **Strong-natural override**: if any detector is very confident
         (≤ 0.10) that the image is natural AND another detector is only
         mildly confident (< 0.85) that it is AI, we trust the strong
         natural vote. This prevents the known Organika bias against
         processed phone/stock photos from flipping the verdict to AI.
         Strategy: ``strong_natural``.
      3. Agreement on the same class bucket → mean probability (``agree``).
      4. Disagreement → mean probability (``disagree``). Fair middle ground;
         both individual scores are still surfaced in the response so a
         reviewer can see where the models split.
    """
    values = list(scores.values())
    if len(values) == 1:
        return values[0], "primary_only"

    min_v, max_v = min(values), max(values)
    if min_v <= 0.10 and max_v < 0.85:
        return min_v, "strong_natural"

    mean = sum(values) / len(values)
    classes = {_classify(v) for v in values}
    if len(classes) == 1:
        return mean, "agree"
    return mean, "disagree"
