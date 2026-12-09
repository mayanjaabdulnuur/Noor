"""Access control for remote use. Two roles: owner (everything) and user (chat, knowledge, library, research).
Local mode (phone, 127.0.0.1) needs none of this. Tokens are stored only as salted PBKDF2 hashes; sessions are random,
stored hashed, expire, and are sent as HttpOnly SameSite=Strict cookies."""
import hashlib
import hmac
import os
import secrets
import time

ITERATIONS = 120_000
COOKIE = "noorx_session"
SESSION_SECONDS = 12 * 3600
MAX_FAILS, LOCK_SECONDS = 5, 300
ROLE_RANK = {"anon": 0, "user": 1, "owner": 2}
PUBLIC_PATHS = ("/", "/login", "/static/", "/api/auth/login", "/api/auth/me", "/api/health")
OWNER_PREFIXES = ("/api/owner", "/api/autonomy", "/api/tasks", "/api/evolution", "/api/training", "/api/migration", "/api/notifications",
                  "/api/reports", "/api/evaluations", "/api/research/topics", "/api/hardware", "/api/auth/set-user-token", "/api/finetune")


def new_token():
    return secrets.token_urlsafe(32)


def hash_token(token, salt=None):
    salt = salt or os.urandom(16).hex()
    h = hashlib.pbkdf2_hmac("sha256", token.encode(), bytes.fromhex(salt), ITERATIONS).hex()
    return f"pbkdf2${ITERATIONS}${salt}${h}"


def verify_token(token, stored):
    try:
        _, it, salt, h = stored.split("$")
        calc = hashlib.pbkdf2_hmac("sha256", token.encode(), bytes.fromhex(salt), int(it)).hex()
    except (ValueError, AttributeError):
        return False
    return hmac.compare_digest(calc, h)


def required_role(method, path):
    """'none' for public paths, 'owner' for administration, else 'user'."""
    if path in PUBLIC_PATHS or path.startswith("/static/"):
        return "none"
    if path.startswith(OWNER_PREFIXES):
        return "owner"
    return "user"


def allowed(role, need):
    return need == "none" or ROLE_RANK.get(role, 0) >= ROLE_RANK[need]


class Authenticator:
    def __init__(self, conn, public_user_access=False, clock=time.time):
        self.conn, self.public, self.clock = conn, public_user_access, clock
        self.fails = {}                       # ip -> (count, first_fail_time)
        self._bearer_cache = {}               # sha256(token) -> role, so PBKDF2 runs once per token per process

    def set_token(self, role, token):
        if role not in ("owner", "user"):
            raise ValueError("role must be owner or user")
        if len(token) < 20:
            raise ValueError("token too short")
        self.conn.execute("INSERT OR REPLACE INTO settings(key,value) VALUES (?,?)", (f"auth:{role}", hash_token(token)))
        self.conn.commit()
        self._bearer_cache.clear()

    def has_token(self, role):
        return self.conn.execute("SELECT 1 FROM settings WHERE key=?", (f"auth:{role}",)).fetchone() is not None

    def _role_of_token(self, token):
        key = hashlib.sha256(token.encode()).hexdigest()
        if key in self._bearer_cache:
            return self._bearer_cache[key]
        role = None
        for r in ("owner", "user"):
            row = self.conn.execute("SELECT value FROM settings WHERE key=?", (f"auth:{r}",)).fetchone()
            if row and verify_token(token, row[0]):
                role = r; break
        if role:
            self._bearer_cache[key] = role
        return role

    def locked(self, ip):
        c, t = self.fails.get(ip, (0, 0))
        return c >= MAX_FAILS and self.clock() - t < LOCK_SECONDS

    def login(self, token, ip="?"):
        """Returns (role, session_id). Raises PermissionError on failure or lockout."""
        if self.locked(ip):
            raise PermissionError("too many failed attempts; try again in a few minutes")
        role = self._role_of_token(token or "")
        if not role:
            c, t = self.fails.get(ip, (0, self.clock()))
            self.fails[ip] = (c + 1, t if c else self.clock())
            raise PermissionError("invalid token")
        self.fails.pop(ip, None)
        sid = secrets.token_urlsafe(32)
        self.conn.execute("DELETE FROM sessions WHERE expires < ?", (self.clock(),))
        self.conn.execute("INSERT INTO sessions(id_hash,role,expires) VALUES (?,?,?)",
                          (hashlib.sha256(sid.encode()).hexdigest(), role, self.clock() + SESSION_SECONDS))
        self.conn.commit()
        return role, sid

    def session_role(self, sid):
        if not sid:
            return None
        r = self.conn.execute("SELECT role,expires FROM sessions WHERE id_hash=?", (hashlib.sha256(sid.encode()).hexdigest(),)).fetchone()
        return r["role"] if r and r["expires"] > self.clock() else None

    def logout(self, sid):
        if sid:
            self.conn.execute("DELETE FROM sessions WHERE id_hash=?", (hashlib.sha256(sid.encode()).hexdigest(),)); self.conn.commit()

    def role_for(self, authorization=None, cookie=None):
        if authorization and authorization.lower().startswith("bearer "):
            if self.locked("bearer"):
                return "anon"
            role = self._role_of_token(authorization[7:].strip())
            if role:
                return role
            c, t = self.fails.get("bearer", (0, self.clock())); self.fails["bearer"] = (c + 1, t if c else self.clock())
        role = self.session_role(cookie)
        if role:
            return role
        return "user" if self.public else "anon"


def startup_problems(cfg, has_owner_token, insecure=False):
    """Refuse to expose NOOR X to a network unless it is protected. Returns a list of problems (empty = OK to start)."""
    srv, host = cfg.get("server", {}), cfg.get("host", "127.0.0.1")
    remote = srv.get("mode") == "remote" or host not in ("127.0.0.1", "localhost", "::1")
    if not remote:
        return []
    probs = []
    if not has_owner_token:
        probs.append("remote mode needs an owner token. Run:  python main.py --set-token owner")
    if not (srv.get("ssl_certfile") and srv.get("ssl_keyfile")) and not srv.get("behind_https_proxy") and not insecure:
        probs.append("remote mode needs HTTPS: set server.ssl_certfile/ssl_keyfile, or run behind an HTTPS reverse proxy and set "
                     "server.behind_https_proxy to true (see deploy/README-DEPLOY.md). --insecure overrides this and is NOT recommended.")
    return probs
