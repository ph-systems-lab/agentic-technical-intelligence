# Smoke test: OIDC sign-in with a real provider

**Status:** passed on 2026-12-04; F1 fixed and its checks rerun on 2026-12-05 ·
**Provider:** Keycloak 26.4 · **Proxy:** Caddy 2.10

This manual test runs the browser sign-in flow end to end against a real OIDC provider, behind an
HTTPS reverse proxy that serves the frontend and the API from one origin. Automated tests already
cover state, nonce, and PKCE validation, ID token validation, CSRF enforcement, access log
redaction, and audit event contents with a fake provider. This test checks only what they cannot:
a real provider's discovery, token exchange, and logout, and the browser's behavior behind HTTPS.

**Not tested:** hosted providers (Microsoft Entra ID, Google, Okta, and others), including those
without an `end_session_endpoint`; cloud deployment, load balancers, certificates from a public CA,
and multiple API instances; reverse proxies other than Caddy, including the nginx setting below;
browsers other than Chrome; and hosts other than Linux. Record those separately if they are tested
later.

## Topology

| Origin | Served by | Routes to |
| --- | --- | --- |
| `https://localhost:8443` | Caddy | the built frontend; `/api/*` to the API at `127.0.0.1:8000`, without the `/api` prefix |
| `https://localhost:8444` | Caddy | Keycloak at `127.0.0.1:18080` |

Caddy issues certificates from its own local CA. The API trusts it through `SSL_CERT_FILE`, and the
browser is only asked to accept the certificate warnings. The API runs with production settings:
`OIDC_ALLOW_LOOPBACK_HTTP=false`, `SESSION_COOKIE_SECURE=true`, and `APP_ENVIRONMENT` unset.

The setup stays separate from the project's resources. It uses its own PostgreSQL container on port
`15432` and its own working directory outside the repository. It doesn't touch `.env`,
`compose.yaml`, or the Compose database. Its containers and volume are named `ati-smoke-*`.

### Deployment requirements found

Any reverse proxy that serves the API under `/api` must meet both of these requirements. Caddy
meets them with the settings below.

- **Rewrite the login state cookie path.** The API scopes the `ati_login_state` cookie to `/auth`.
  Behind a proxy that strips `/api`, the browser sees the callback at `/api/auth/callback` and does
  not send the cookie unless the proxy rewrites its path to `/api/auth`. Without the rewrite, every
  sign-in fails. The Vite development server does this through `cookiePathRewrite`. In Caddy, use
  `header_down Set-Cookie "(?i)path=/auth(;|$)" "Path=/api/auth$1"`; in nginx, use
  `proxy_cookie_path /auth /api/auth;`.
- **Redact query strings from proxy logs.** The API redacts query strings from its own access log,
  but a proxy logs the full request. An unfiltered Caddy access log records the callback's `code`
  and `state` in the request URI. It also records `state`, `nonce`, and the PKCE challenge in the
  `Location` header that redirects to the provider. Redact both, and drop `Referer`, in proxy and
  load balancer request logs. In Caddy, configure this as the site's only access log, because Caddy
  writes every request to each configured log. T6 verified the filter, and Caddy already redacts
  `Cookie` and `Set-Cookie`.

  ```caddyfile
  log {
      output file /var/log/caddy/access.log
      format filter {
          request>uri regexp \?.* ?[redacted]
          request>headers>Referer delete
          resp_headers>Location regexp \?.* ?[redacted]
      }
  }
  ```

## Setup

Requires Docker on Linux (Caddy uses host networking), bash, uv, and the frontend dependencies (`npm ci` in `frontend/`). Ports `8000`,
`8443`, `8444`, `15432`, and `18080` must be free, so stop a local API first. Run the commands from
the repository root, in one terminal unless stated otherwise.

1. Generate throwaway secrets. They exist only in `$SMOKE_DIR` and are deleted at teardown.

   ```bash
   export SMOKE_DIR="${TMPDIR:-/tmp}/ati-oidc-smoke"
   mkdir -m 700 "$SMOKE_DIR"
   cat > "$SMOKE_DIR/secrets.env" <<EOF
   PG_PASSWORD=$(openssl rand -hex 16)
   KC_ADMIN_PASSWORD=$(openssl rand -hex 16)
   USER_A_PASSWORD=$(openssl rand -hex 12)
   USER_B_PASSWORD=$(openssl rand -hex 12)
   EOF
   chmod 600 "$SMOKE_DIR/secrets.env"
   . "$SMOKE_DIR/secrets.env"
   ```

2. Start PostgreSQL and Keycloak. Keycloak's issuer is fixed to the HTTPS origin served by Caddy.

   ```bash
   docker run -d --name ati-smoke-postgres -p 127.0.0.1:15432:5432 \
     -e POSTGRES_USER=ati -e POSTGRES_PASSWORD="$PG_PASSWORD" -e POSTGRES_DB=ati postgres:18
   docker run -d --name ati-smoke-keycloak -p 127.0.0.1:18080:8080 \
     -e KC_BOOTSTRAP_ADMIN_USERNAME=admin -e KC_BOOTSTRAP_ADMIN_PASSWORD="$KC_ADMIN_PASSWORD" \
     quay.io/keycloak/keycloak:26.4 \
     start-dev --hostname=https://localhost:8444 --proxy-headers=xforwarded
   ```

3. Build the frontend and start Caddy. Caddy uses the host network to reach the API and Keycloak on
   loopback.

   ```bash
   (cd frontend && npx vite build --outDir "$SMOKE_DIR/frontend" --emptyOutDir)
   cat > "$SMOKE_DIR/Caddyfile" <<'EOF'
   {
       local_certs
       skip_install_trust
   }

   https://localhost:8443 {
       # TEST ONLY: logs callback secrets unredacted, to show the leak (T3).
       # Never use it in a deployment; use only the redacted log there.
       log raw {
           output file /data/app-access-raw.log
       }
       # The recommended log from "Deployment requirements found" (T6).
       log redacted {
           output file /data/app-access.log
           format filter {
               request>uri regexp \?.* ?[redacted]
               request>headers>Referer delete
               resp_headers>Location regexp \?.* ?[redacted]
           }
       }
       handle_path /api/* {
           reverse_proxy 127.0.0.1:8000 {
               header_down Set-Cookie "(?i)path=/auth(;|$)" "Path=/api/auth$1"
           }
       }
       handle {
           root * /srv
           try_files {path} /index.html
           file_server
       }
   }

   https://localhost:8444 {
       reverse_proxy 127.0.0.1:18080
   }
   EOF
   docker run -d --name ati-smoke-caddy --network host \
     -v "$SMOKE_DIR/Caddyfile:/etc/caddy/Caddyfile:ro" -v "$SMOKE_DIR/frontend:/srv:ro" \
     -v ati-smoke-caddy-data:/data caddy:2.10
   sleep 3
   docker cp ati-smoke-caddy:/data/caddy/pki/authorities/local/root.crt "$SMOKE_DIR/caddy-root.crt"
   ```

4. Create the realm, a confidential client with PKCE, and two test users.

   ```bash
   until curl -sf --cacert "$SMOKE_DIR/caddy-root.crt" https://localhost:8444/realms/master >/dev/null
   do sleep 2; done
   kc() { docker exec ati-smoke-keycloak /opt/keycloak/bin/kcadm.sh "$@"; }
   kc config credentials --server http://localhost:8080 --realm master \
     --user admin --password "$KC_ADMIN_PASSWORD"
   kc create realms -s realm=ati-smoke -s enabled=true
   CLIENT_UUID=$(kc create clients -r ati-smoke -i -s clientId=ati-api -s publicClient=false \
     -s standardFlowEnabled=true -s directAccessGrantsEnabled=false \
     -s 'redirectUris=["https://localhost:8443/api/auth/callback"]' \
     -s 'attributes."post.logout.redirect.uris"=https://localhost:8443/login?logged_out=1' \
     -s 'attributes."pkce.code.challenge.method"=S256')
   echo "CLIENT_SECRET=$(kc get "clients/$CLIENT_UUID/client-secret" -r ati-smoke \
     --fields value --format csv --noquotes)" >> "$SMOKE_DIR/secrets.env"
   for u in a b; do
     kc create users -r ati-smoke -s username=smoke-$u -s enabled=true -s emailVerified=true \
       -s email=smoke-$u@example.test -s firstName=Smoke -s lastName=${u^^}
     pw="USER_${u^^}_PASSWORD"
     kc set-password -r ati-smoke --username smoke-$u --new-password "${!pw}"
   done
   . "$SMOKE_DIR/secrets.env"
   ```

5. Configure and migrate the API.

   ```bash
   cat > "$SMOKE_DIR/api.env" <<EOF
   DATABASE_URL=postgresql+psycopg://ati:$PG_PASSWORD@127.0.0.1:15432/ati
   OIDC_ISSUER=https://localhost:8444/realms/ati-smoke
   OIDC_CLIENT_ID=ati-api
   OIDC_CLIENT_SECRET=$CLIENT_SECRET
   OIDC_REDIRECT_URI=https://localhost:8443/api/auth/callback
   OIDC_POST_LOGOUT_REDIRECT_URI=https://localhost:8443/login?logged_out=1
   OIDC_ALLOW_LOOPBACK_HTTP=false
   SESSION_COOKIE_SECURE=true
   POST_LOGIN_REDIRECT_PATH=/
   LOGIN_ERROR_REDIRECT_PATH=/login?error=login_failed
   SSL_CERT_FILE=$SMOKE_DIR/caddy-root.crt
   EOF
   chmod 600 "$SMOKE_DIR/api.env"
   uv run --env-file "$SMOKE_DIR/api.env" alembic upgrade head
   ```

6. In a second terminal, start the API and keep it running:

   ```bash
   export SMOKE_DIR="${TMPDIR:-/tmp}/ati-oidc-smoke"
   uv run --env-file "$SMOKE_DIR/api.env" \
     uvicorn agentic_technical_intelligence.api.main:app --port 8000 2>&1 | tee -a "$SMOKE_DIR/api.log"
   ```

The engineers need no roles or customer assignments, because this test checks only that requests
are authenticated, not which customers they can access.

## Browser checks

Use a fresh private window. Don't import Caddy's root certificate into a trust store. Open
<https://localhost:8444/realms/ati-smoke> and <https://localhost:8443> once each, and accept the
certificate warnings. Keep the developer tools open on the **Network** tab with **Preserve log**
(**Keep log** in some Chrome versions) turned on. Chrome blocks pasting into the console until you
type `allow pasting` there; it asks again in each private window. Run
`grep USER_ "$SMOKE_DIR/secrets.env"` to see the test users' passwords.

| # | Steps | Expected |
| --- | --- | --- |
| B1 | Open <https://localhost:8443> and select **Sign in**. Sign in at Keycloak as `smoke-a`. | Keycloak's page is on `https://localhost:8444`. You land on `https://localhost:8443/` as **Smoke A**. Neither address bar ever shows a provider error. |
| B2 | In **Storage** (Firefox) or **Application** (Chrome), look at the cookies for `https://localhost:8443`. | `ati_session` is `Secure`, `HttpOnly`, and `SameSite=Lax`, with path `/`. `ati_login_state` is gone. The response to `/api/auth/login` set `ati_login_state` with path `/api/auth` and `Secure`; if the Network log doesn't show it, check with `curl -s -o /dev/null -D - --cacert "$SMOKE_DIR/caddy-root.crt" https://localhost:8443/api/auth/login`. |
| B3 | In the console, run `await fetch("/api/customers").then(r => r.status)`, then `await fetch("/api/investigations", {method: "POST", headers: {"X-CSRF-Token": "wrong", "Content-Type": "application/json"}, body: "{}"}).then(r => r.status)`. | `200`, then `403`. |
| B4 | Select **Sign out**. | Keycloak asks you to confirm. Record whether it does. After you confirm, you land on `https://localhost:8443/login?logged_out=1`, which says "Returned from identity provider logout." **Sign out of your identity provider** is still offered, because the application can't tell whether the provider session ended. |
| B5 | Select **Sign in** again. | Keycloak asks for credentials rather than signing `smoke-a` in silently. Sign in as `smoke-b`, and you land as **Smoke B**. |
| B6 | Run `docker exec ati-smoke-postgres psql -U ati -d ati -c "UPDATE identity.sessions SET expires_at = now() WHERE expires_at > now()"` in a terminal. Wait a few seconds on the Investigations page, which refreshes itself, then reload the page. Select **Sign out of your identity provider**, and when Keycloak asks you to confirm, go back without confirming. Open <https://localhost:8443> in a new tab, select **Sign out of your identity provider** there, and confirm. Then select **Sign in**, but don't sign in. | You return to the login page with "Your session has ended." and **Sign out of your identity provider**. Both remain after the reload, after going back from Keycloak, and in the new tab. After you confirm, you land on `/login?logged_out=1`. **Sign in** shows Keycloak's sign-in form rather than signing `smoke-b` in silently. |
| B7 | Open <https://localhost:8443/api/auth/callback?error=access_denied&error_description=provider-text&state=x>. | You land on `/login?error=login_failed` with a generic message. Neither the address bar nor the page shows `access_denied` or `provider-text`. |

## Terminal checks

Run these after the browser checks.

| # | Steps | Expected |
| --- | --- | --- |
| T1 | `curl -s --cacert "$SMOKE_DIR/caddy-root.crt" https://localhost:8444/realms/ati-smoke/.well-known/openid-configuration` | The `issuer` matches `OIDC_ISSUER`. Every endpoint, including `end_session_endpoint`, uses `https://localhost:8444`. |
| T2 | `grep -cE "code=\|state=\|$CLIENT_SECRET\|$USER_A_PASSWORD\|$USER_B_PASSWORD" "$SMOKE_DIR/api.log"` | `0`. Callback lines read `GET /auth/callback?[redacted]`. |
| T3 | `docker exec ati-smoke-caddy grep -c 'callback?state=' /data/app-access-raw.log` | At least `1`. Without filtering, the proxy logs callback secrets. |
| T4 | Sign in in the browser. Then run `docker stop ati-smoke-keycloak`, restart the API (stop it with Ctrl+C and rerun step 6), and select **Sign out**. Run `docker start ati-smoke-keycloak` afterward. | You are signed out of the application. The API logs `Provider logout unavailable`, and the login page says that only the application session ended. |
| T5 | `docker exec ati-smoke-postgres psql -U ati -d ati -c "SELECT occurred_at, event_type, outcome, reason, engineer_id, session_id FROM audit.authentication_events ORDER BY occurred_at"` | In order: `login` `success` (A), `csrf_validation` `failure` `csrf_token_invalid` (A), `logout` `success` (A), `login` `success` (B), `login` `failure` `provider_error` with no engineer (B7), `login` `success` (T4), `logout` `success` (T4). B6 adds no event, because expiry isn't audited. Successes and the CSRF rejection carry the engineer's and session's IDs. |
| T6 | `docker exec ati-smoke-caddy grep -cE 'code=\|state=\|nonce=\|challenge=' /data/app-access.log` | `0`. `Cookie` and `Set-Cookie` show `REDACTED`. |

## Teardown

Stop the API, close the private window, and run:

```bash
docker rm -f -v ati-smoke-caddy ati-smoke-keycloak ati-smoke-postgres
docker volume rm ati-smoke-caddy-data
rm -rf "$SMOKE_DIR"
```

## Results

**Date:** 2026-12-04 · **Browser:** Chrome, private window (version not
recorded) · **Host:** Linux, Docker

| Check | Result | Notes |
| --- | --- | --- |
All checks passed as written; B6 fails if the page is reloaded (F1). Observations:

- **B3:** the console shows `GET /api/demo/access 404` on every page, which is expected because
  Demo Mode is off.
- **B4:** Keycloak showed "Do you want to log out?" because no `id_token_hint` is sent.
- **B6:** passes only without a reload; see F1.
- **T5:** one extra Smoke B `login` `success`, from F1.
- **T6:** none of the 4 codes, 8 state values, 8 nonces, and 8 PKCE challenges in the raw log
  appear in the redacted log.

**F1: a reload after expiry loses provider sign-out.** The frontend keeps the expiry reason in
memory only (`frontend/src/session/SessionProvider.tsx`). After a reload, the login page shows
neither the expiry message nor **Sign out of your identity provider**, so the next **Sign in**
silently reuses the provider session. On a shared computer, the next person could sign in as the previous engineer. Fixed
and rerun below.

### Rerun after the F1 fix

**Date:** 2026-12-05 · **Code:** includes the uncommitted fix · **Browser:**
Chrome 157.0.8103.78, headless, in a fresh incognito context, driven by a `playwright-core` script
that followed the steps above · **Host:** Linux, Docker

The fix remembers in browser storage that the browser has signed in before. After a sign-in, a
browser without a valid session always offers provider sign-out, because the application can't tell
whether the provider session still exists. Only the checks that the fix affects were rerun, on a new
setup, with the updated B4 and B6 steps.

| Check | Result | Notes |
| --- | --- | --- |
| B1 | Passed | Keycloak's page was on `https://localhost:8444`; landed as Smoke A. |
| B4 | Passed | Keycloak asked to confirm. The login page offered provider sign-out after the return. |
| B5 | Passed | Keycloak asked for credentials; landed as Smoke B. |
| B6 | Passed | The expiry message and provider sign-out appeared after expiry, after the reload, after going back from Keycloak's confirmation, and in a new tab. After the confirmed logout, **Sign in** showed Keycloak's sign-in form. |
| T2 | Passed | `0`. |
| T5 | Passed for the checks run | `login` `success` (A), `logout` `success` (A), `login` `success` (B), all with the engineer's and session's IDs. B6 added no event and no extra login. B3, B7, and T4 weren't run, so their events are absent. |

Not rerun, because the fix doesn't affect them: B2, B3, B7, T1, T3, T4, and T6.
