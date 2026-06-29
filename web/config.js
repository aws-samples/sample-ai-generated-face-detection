// Injected at build time by the CDK deployment.
// Left as a placeholder in the repo; the deploy script
// ``scripts/deploy_web_bundle.sh`` overwrites this on the way to S3
// with the actual API Gateway URL so the browser hits the API
// directly (not through CloudFront, which is configured as a
// static-asset distribution only and rejects POST with 403).
window.APP_CONFIG = {
  apiBase: "https://<your-api-id>.execute-api.us-east-1.amazonaws.com/prod",
  tenantId: "web-demo",
};
