"""Web-UI session authentication primitives.

Modules in this package are bundled into BOTH the regional
``Session_Check_Lambda`` zip and the Lambda@Edge ``basic_auth`` zip
(see ``infrastructure/stacks/pipeline_stack.py``). Keep them
dependency-free: standard library only.

A future cookie issuer added to this codebase MUST respect the
Allowed_Username discipline enforced today by
``lambda_handlers.session_check_handler``. The Lambda@Edge verifier
accepts any well-formed cookie whose HMAC matches its embedded
``user`` against ``SESSION_SECRET``; a misbehaving issuer that signs
arbitrary usernames would mint accepted cookies for those usernames.
"""
