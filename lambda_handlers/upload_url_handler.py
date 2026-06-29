"""Lambda handler for POST /api/upload-url — issues a presigned S3 PUT URL.

The browser uses the returned URL to upload the image directly to the intake
bucket, then calls /api/detect with the returned s3_bucket + s3_key.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from typing import Any, Dict

import boto3

from src.config import Config
from src.logger import ContextLogger, get_logger
from src.utils import RequestTracer

logger = get_logger(__name__, Config.LOG_LEVEL)
context_logger = ContextLogger(logger)

ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/webp"}
MAX_FILE_MB = 50
PRESIGN_TTL_SECONDS = 300  # 5 minutes


def _cors_headers() -> Dict[str, str]:
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Headers": "Content-Type,X-Tenant-ID,X-Request-ID",
        "Access-Control-Allow-Methods": "POST,OPTIONS",
        "Access-Control-Max-Age": "300",
    }


def lambda_handler(event: Dict[str, Any], _context: Any) -> Dict[str, Any]:
    # CORS preflight
    method = event.get("httpMethod") or event.get("requestContext", {}).get("http", {}).get("method")
    if method == "OPTIONS":
        return {"statusCode": 204, "headers": _cors_headers(), "body": ""}

    request_id = RequestTracer.get_request_id_from_headers(event.get("headers") or {})
    context_logger.set_context(request_id=request_id)

    try:
        body = json.loads(event.get("body") or "{}")
        headers = event.get("headers") or {}
        tenant_id = (
            headers.get("X-Tenant-ID")
            or headers.get("x-tenant-id")
            or body.get("tenant_id")
            or "web-demo"
        )

        content_type = (body.get("content_type") or "").lower()
        if content_type not in ALLOWED_CONTENT_TYPES:
            return _bad_request(
                request_id,
                "UNSUPPORTED_CONTENT_TYPE",
                f"content_type must be one of {sorted(ALLOWED_CONTENT_TYPES)}",
            )

        filename = body.get("filename") or "upload"
        ext = _ext_for(content_type)
        image_id = str(uuid.uuid4())
        today = datetime.utcnow().strftime("%Y/%m/%d")
        safe_tenant = _slug(tenant_id) or "web-demo"
        safe_name = _slug(filename.rsplit(".", 1)[0])[:40] or "image"
        s3_key = f"{safe_tenant}/web-upload/{today}/{image_id}-{safe_name}{ext}"
        s3_bucket = os.environ.get("S3_INTAKE_BUCKET_NAME", Config.S3_INTAKE_BUCKET_NAME)

        s3 = boto3.client("s3", region_name=Config.AWS_REGION)
        upload_url = s3.generate_presigned_url(
            ClientMethod="put_object",
            Params={
                "Bucket": s3_bucket,
                "Key": s3_key,
                "ContentType": content_type,
            },
            ExpiresIn=PRESIGN_TTL_SECONDS,
        )

        payload = {
            "upload_url": upload_url,
            "s3_bucket": s3_bucket,
            "s3_key": s3_key,
            "image_id": image_id,
            "expires_in": PRESIGN_TTL_SECONDS,
            "max_size_mb": MAX_FILE_MB,
            "request_id": request_id,
        }
        context_logger.info(
            "Issued presigned upload URL",
        )
        return _ok(request_id, payload)

    except json.JSONDecodeError:
        return _bad_request(request_id, "INVALID_JSON", "Request body is not valid JSON")
    except Exception as exc:  # noqa: BLE001
        context_logger.error(f"upload-url error: {exc}")
        return _error(request_id, 500, "INTERNAL_SERVER_ERROR", "An unexpected error occurred")


def _ok(request_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "statusCode": 200,
        "headers": {
            "Content-Type": "application/json",
            "X-Request-ID": request_id,
            **_cors_headers(),
        },
        "body": json.dumps(payload),
    }


def _bad_request(request_id: str, code: str, message: str) -> Dict[str, Any]:
    return _error(request_id, 400, code, message)


def _error(request_id: str, status: int, code: str, message: str) -> Dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {
            "Content-Type": "application/json",
            "X-Request-ID": request_id,
            **_cors_headers(),
        },
        "body": json.dumps({
            "error_code": code,
            "error_message": message,
            "request_id": request_id,
        }),
    }


def _ext_for(content_type: str) -> str:
    return {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
    }.get(content_type, ".bin")


_SAFE_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")


def _slug(value: str) -> str:
    return "".join(c if c in _SAFE_CHARS else "-" for c in value).strip("-")
