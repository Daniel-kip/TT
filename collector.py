"""
data/collector.py

Multi-source cybersecurity data pipeline.
Sources:
  - NIST NVD REST API v2  (CVEs)
  - MITRE ATT&CK STIX v2  (attack techniques + mitigations)
  - Stack Exchange API     (security Q&A)
  - Synthetic QA           (expert-curated seed pairs)
  - NSL-KDD                (network intrusion, tabular)
"""

import os
import re
import json
import time
import logging
import requests
from pathlib import Path
from typing import Generator, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# DATA SCHEMAS
# ─────────────────────────────────────────────────────────────

@dataclass
class QASample:
    """Unified schema for all Q&A training samples."""
    question: str
    answer: str
    source: str              # nvd | mitre | stackexchange | synthetic
    tags: list               # e.g. ["sql-injection", "web-security"]
    difficulty: str = "medium"   # easy | medium | hard
    verified: bool = False

    def to_instruction_format(self) -> dict:
        """
        Convert to instruction-tuning format.
        Compatible with Alpaca / ChatML style fine-tuning.
        """
        return {
            "instruction": self.question,
            "input": "",
            "output": self.answer,
            "source": self.source,
            "tags": self.tags,
        }

    def to_chat_format(self) -> dict:
        """
        Convert to multi-turn chat format (OpenAI messages style).
        """
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": self.question},
                {"role": "assistant", "content": self.answer},
            ],
            "source": self.source,
            "tags": self.tags,
        }


SYSTEM_PROMPT = (
    "You are CyberMind, an expert cybersecurity AI assistant. "
    "You have deep knowledge of vulnerabilities, attack techniques, defensive strategies, "
    "network security, malware analysis, penetration testing, and security operations. "
    "Provide accurate, detailed, and actionable cybersecurity information."
)


# ─────────────────────────────────────────────────────────────
# HTTP SESSION WITH RETRY & RATE LIMITING
# ─────────────────────────────────────────────────────────────

class RateLimitedSession:
    """Requests session with automatic retry and rate limiting."""

    def __init__(self, requests_per_second: float = 1.0):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "CyberMind-DataCollector/1.0"})
        self.min_interval = 1.0 / requests_per_second
        self._last_request = 0.0

    def get(self, url: str, **kwargs) -> requests.Response:
        elapsed = time.time() - self._last_request
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

        for attempt in range(3):
            try:
                resp = self.session.get(url, timeout=30, **kwargs)
                self._last_request = time.time()
                resp.raise_for_status()
                return resp
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 429:  # Rate limited
                    wait = int(e.response.headers.get("Retry-After", 30))
                    logger.warning(f"Rate limited. Waiting {wait}s...")
                    time.sleep(wait)
                elif e.response.status_code >= 500:
                    time.sleep(2 ** attempt)
                else:
                    raise
            except requests.exceptions.ConnectionError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Failed after 3 attempts: {url}")


# ─────────────────────────────────────────────────────────────
# SOURCE 1: NIST NVD CVE DATABASE
# ─────────────────────────────────────────────────────────────

class NVDCollector:
    """
    Collects CVE data from the NIST NVD REST API v2.
    Generates structured Q&A pairs from vulnerability records.
    Docs: https://nvd.nist.gov/developers/vulnerabilities
    """

    API_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"

    def __init__(self, api_key: Optional[str] = None):
        rps = 5.0 if api_key else 0.15   # 50 req/30s with key, 5 req/30s without
        self.session = RateLimitedSession(requests_per_second=rps)
        self.headers = {"apiKey": api_key} if api_key else {}

    def _extract_cvss(self, cve: dict) -> tuple[Optional[float], str]:
        """Extract CVSS score and severity from CVE metrics."""
        metrics = cve.get("metrics", {})
        for key in ["cvssMetricV31", "cvssMetricV30", "cvssMetricV2"]:
            if key in metrics and metrics[key]:
                data = metrics[key][0].get("cvssData", {})
                return data.get("baseScore"), data.get("baseSeverity", "UNKNOWN")
        return None, "UNKNOWN"

    def _extract_weaknesses(self, cve: dict) -> list[str]:
        """Extract CWE IDs from CVE weaknesses."""
        cwes = []
        for weakness in cve.get("weaknesses", []):
            for desc in weakness.get("description", []):
                if desc.get("lang") == "en":
                    cwes.append(desc.get("value", ""))
        return [c for c in cwes if c and not c.startswith("NVD-")]

    def _cve_to_qa(self, vuln: dict) -> Optional[QASample]:
        cve = vuln.get("cve", {})
        cve_id = cve.get("id", "")

        descriptions = cve.get("descriptions", [])
        desc = next((d["value"] for d in descriptions if d.get("lang") == "en"), None)
        if not desc or len(desc) < 30:
            return None

        score, severity = self._extract_cvss(cve)
        cwes = self._extract_weaknesses(cve)
        published = cve.get("published", "")[:10]

        # Build a rich, informative answer
        answer_parts = [desc.rstrip(".") + "."]

        if score:
            answer_parts.append(
                f"This vulnerability has a CVSS base score of {score}/10 "
                f"({severity} severity)."
            )

        if cwes:
            answer_parts.append(f"Weakness type(s): {', '.join(cwes[:3])}.")

        if published:
            answer_parts.append(f"Published: {published}.")

        # Add remediation advice based on severity
        if severity in ("CRITICAL", "HIGH"):
            answer_parts.append(
                "Organizations should apply vendor patches immediately and "
                "implement compensating controls if patches are unavailable."
            )

        return QASample(
            question=f"What is {cve_id} and what is its security impact?",
            answer=" ".join(answer_parts),
            source="nvd",
            tags=[severity.lower(), "cve"] + [c.lower().replace("-", "") for c in cwes[:2]],
            difficulty="hard" if severity in ("CRITICAL", "HIGH") else "medium",
        )

    def collect(self, max_records: int = 5000, start_year: int = 2020) -> Generator:
        """Yield QASample objects from NVD."""
        pub_start = f"{start_year}-01-01T00:00:00.000"
        results_per_page = 100
        start_index = 0
        collected = 0

        pbar = tqdm(total=max_records, desc="NVD CVEs", unit="cve")

        while collected < max_records:
            params = {
                "resultsPerPage": results_per_page,
                "startIndex": start_index,
                "pubStartDate": pub_start,
            }
            try:
                resp = self.session.get(self.API_URL, params=params, headers=self.headers)
                data = resp.json()
            except Exception as e:
                logger.error(f"NVD API error at index {start_index}: {e}")
                break

            vulnerabilities = data.get("vulnerabilities", [])
            if not vulnerabilities:
                break

            for vuln in vulnerabilities:
                sample = self._cve_to_qa(vuln)
                if sample:
                    yield sample
                    collected += 1
                    pbar.update(1)
                    if collected >= max_records:
                        break

            start_index += results_per_page
            if start_index >= data.get("totalResults", 0):
                break

        pbar.close()


# ─────────────────────────────────────────────────────────────
# SOURCE 2: MITRE ATT&CK
# ─────────────────────────────────────────────────────────────

class MITRECollector:
    """
    Collects from MITRE ATT&CK Enterprise STIX bundle.
    Generates Q&A pairs for: techniques, mitigations, groups, software.
    """

    STIX_URL = "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"

    def __init__(self):
        self.session = RateLimitedSession(requests_per_second=2.0)

    def _get_stix_bundle(self) -> dict:
        logger.info("Downloading MITRE ATT&CK STIX bundle...")
        resp = self.session.get(self.STIX_URL)
        return resp.json()

    def _clean(self, text: str, max_len: int = 1200) -> str:
        text = re.sub(r'\(Citation:[^)]+\)', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text[:max_len].rsplit(' ', 1)[0] + '...' if len(text) > max_len else text

    def _get_attack_id(self, obj: dict) -> str:
        for ref in obj.get("external_references", []):
            if ref.get("source_name") == "mitre-attack":
                return ref.get("external_id", "")
        return ""

    def collect(self, include_subtechniques: bool = True) -> Generator:
        try:
            bundle = self._get_stix_bundle()
        except Exception as e:
            logger.error(f"Failed to fetch MITRE ATT&CK: {e}")
            yield from self._fallback_samples()
            return

        objects_by_id = {obj["id"]: obj for obj in bundle.get("objects", [])}

        # Build mitigation map: technique_id -> [mitigation descriptions]
        mitigation_map: dict[str, list] = {}
        for obj in bundle.get("objects", []):
            if obj.get("type") == "relationship" and obj.get("relationship_type") == "mitigates":
                technique_id = obj.get("target_ref", "")
                mitigation_ref = obj.get("source_ref", "")
                mitigation = objects_by_id.get(mitigation_ref, {})
                if mitigation and technique_id not in mitigation_map:
                    mitigation_map[technique_id] = []
                if mitigation.get("description"):
                    mitigation_map.setdefault(technique_id, []).append(
                        self._clean(mitigation["description"], 400)
                    )

        techniques = [
            obj for obj in bundle.get("objects", [])
            if obj.get("type") == "attack-pattern"
            and not (not include_subtechniques and "." in self._get_attack_id(obj))
        ]

        for tech in tqdm(techniques, desc="MITRE Techniques"):
            name = tech.get("name", "")
            description = tech.get("description", "")
            if not name or not description:
                continue

            attack_id = self._get_attack_id(tech)
            tactics = [p["phase_name"].replace("-", " ").title()
                       for p in tech.get("kill_chain_phases", [])]
            platforms = tech.get("x_mitre_platforms", [])
            detection = tech.get("x_mitre_detection", "")
            mitigations = mitigation_map.get(tech.get("id", ""), [])

            clean_desc = self._clean(description)

            # Q1: What is this technique?
            yield QASample(
                question=f"Explain the {name} attack technique ({attack_id}).",
                answer=(
                    f"{name} ({attack_id}) is a {', '.join(tactics)} technique. "
                    f"{clean_desc} "
                    f"Targeted platforms: {', '.join(platforms)}."
                ),
                source="mitre",
                tags=["mitre-attack", attack_id.lower()] + [t.lower().replace(" ", "-") for t in tactics],
                difficulty="hard",
                verified=True,
            )

            # Q2: How to detect?
            if detection:
                yield QASample(
                    question=f"How do you detect {name} ({attack_id})?",
                    answer=f"Detection for {name}: {self._clean(detection, 800)}",
                    source="mitre",
                    tags=["detection", "blue-team", attack_id.lower()],
                    difficulty="hard",
                    verified=True,
                )

            # Q3: How to mitigate?
            if mitigations:
                mit_text = " ".join(mitigations[:2])
                yield QASample(
                    question=f"What are the mitigations for {name} ({attack_id})?",
                    answer=f"Recommended mitigations for {name}: {mit_text}",
                    source="mitre",
                    tags=["mitigation", "defense", attack_id.lower()],
                    difficulty="medium",
                    verified=True,
                )

    def _fallback_samples(self) -> Generator:
        """Yield minimal fallback data if MITRE is unreachable."""
        fallbacks = [
            QASample(
                question="What is Spearphishing Attachment (T1566.001)?",
                answer="Spearphishing Attachment (T1566.001) is an Initial Access technique where adversaries send spearphishing emails with a malicious attachment to gain access. The attachment often requires the target to execute a malicious macro or exploit a software vulnerability. It is one of the most common initial access vectors used by threat actors. Detection: Monitor for suspicious email attachments and unusual process creation from email client processes. Mitigation: Anti-phishing training, email sandboxing, disabling macros, and endpoint protection.",
                source="mitre", tags=["phishing", "initial-access"], verified=True
            ),
        ]
        yield from fallbacks


# ─────────────────────────────────────────────────────────────
# SOURCE 3: STACK EXCHANGE (Security)
# ─────────────────────────────────────────────────────────────

class StackExchangeCollector:
    """
    Collects high-quality Q&A from security.stackexchange.com.
    Uses the Stack Exchange API v2.3 (free, 300 req/day unauthenticated).
    """

    API_URL = "https://api.stackexchange.com/2.3"

    def __init__(self, api_key: Optional[str] = None):
        # SE API: 300 req/day unauth, 10000 req/day with key
        self.session = RateLimitedSession(requests_per_second=0.5)
        self.api_key = api_key

    def collect(self, max_posts: int = 2000, min_score: int = 5) -> Generator:
        """
        Fetch top-scored questions with accepted answers.
        min_score: minimum question score to filter low-quality posts.
        """
        page = 1
        collected = 0
        pbar = tqdm(total=max_posts, desc="StackExchange Q&A", unit="post")

        while collected < max_posts:
            params = {
                "page": page,
                "pagesize": 100,
                "order": "desc",
                "sort": "votes",
                "site": "security",
                "filter": "withbody",  # Include post body
                "min": min_score,
            }
            if self.api_key:
                params["key"] = self.api_key

            try:
                resp = self.session.get(f"{self.API_URL}/questions", params=params)
                data = resp.json()
            except Exception as e:
                logger.error(f"StackExchange API error: {e}")
                break

            questions = data.get("items", [])
            if not questions:
                break

            # For each question, fetch the accepted answer
            q_ids = [str(q["question_id"]) for q in questions if q.get("is_answered")]
            if not q_ids:
                page += 1
                continue

            # Batch-fetch answers
            try:
                ans_resp = self.session.get(
                    f"{self.API_URL}/questions/{';'.join(q_ids)}/answers",
                    params={**params, "sort": "votes", "filter": "withbody"}
                )
                answers_by_qid = {}
                for ans in ans_resp.json().get("items", []):
                    qid = ans.get("question_id")
                    if qid not in answers_by_qid or ans.get("score", 0) > answers_by_qid[qid].get("score", 0):
                        answers_by_qid[qid] = ans
            except Exception:
                page += 1
                continue

            for q in questions:
                qid = q.get("question_id")
                if qid not in answers_by_qid:
                    continue

                question_text = self._clean_html(q.get("title", ""))
                answer_text = self._clean_html(answers_by_qid[qid].get("body", ""))
                tags = q.get("tags", [])

                if len(answer_text) < 100:
                    continue

                # Truncate very long answers
                if len(answer_text) > 2000:
                    answer_text = answer_text[:2000].rsplit('. ', 1)[0] + '.'

                yield QASample(
                    question=question_text,
                    answer=answer_text,
                    source="stackexchange",
                    tags=tags,
                    difficulty="medium",
                )
                collected += 1
                pbar.update(1)
                if collected >= max_posts:
                    break

            page += 1
            if not data.get("has_more", False):
                break

        pbar.close()

    @staticmethod
    def _clean_html(text: str) -> str:
        """Strip HTML tags and decode entities."""
        text = re.sub(r'<code>[^<]+</code>', '[CODE]', text)  # Preserve code context
        text = re.sub(r'<[^>]+>', ' ', text)
        text = text.replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')
        text = text.replace('&#39;', "'").replace('&quot;', '"')
        text = re.sub(r'\s+', ' ', text).strip()
        return text


# ─────────────────────────────────────────────────────────────
# SOURCE 4: CURATED SYNTHETIC Q&A (Expert-verified seed data)
# ─────────────────────────────────────────────────────────────

SYNTHETIC_QA: list[dict] = [
    {
        "q": "What is the difference between authentication and authorization?",
        "a": "Authentication verifies identity — it answers 'Who are you?' using credentials like passwords, certificates, or biometrics. Authorization determines permissions — it answers 'What are you allowed to do?' after identity is confirmed. Example: logging into a system is authentication; being allowed to access /admin after login is authorization. Common failure: systems that authenticate correctly but have broken authorization (IDOR, privilege escalation). In OAuth2, authentication is handled by the identity provider; authorization is the scope granted to the client. Always apply the principle of least privilege in authorization design.",
        "tags": ["authentication", "authorization", "iam", "fundamentals"],
    },
    {
        "q": "Explain how TLS 1.3 improves security over TLS 1.2.",
        "a": "TLS 1.3 makes several significant improvements over TLS 1.2: (1) Reduced handshake latency — 1-RTT instead of 2-RTT for new connections, 0-RTT for session resumption (though 0-RTT has replay attack risk). (2) Removed weak algorithms — RC4, DES, 3DES, MD5, SHA-1, RSA key exchange, and non-PFS cipher suites are all removed. (3) Forward secrecy is mandatory — only ephemeral Diffie-Hellman (ECDHE) key exchange is supported, meaning compromise of the server private key does not expose past sessions. (4) Encrypted handshake — certificate and most handshake messages are encrypted earlier. (5) Simplified cipher suites — only 5 suites vs 37+ in TLS 1.2. Organizations should disable TLS 1.0/1.1 and prioritize TLS 1.3.",
        "tags": ["tls", "cryptography", "protocols", "network-security"],
    },
    {
        "q": "How does a buffer overflow exploit work and what defenses exist?",
        "a": "A buffer overflow occurs when a program writes data beyond the allocated buffer boundary, overwriting adjacent memory. In a classic stack-based overflow, an attacker overwrites the saved return address on the stack to redirect execution to shellcode. Steps: (1) Find a vulnerable function (strcpy, gets, sprintf with no bounds checking), (2) Determine the offset to the return address using a cyclic pattern, (3) Overwrite return address with shellcode address or ROP gadget address. Modern defenses include: Stack Canaries (GCC's -fstack-protector) — a random value placed before the return address, checked before function return; ASLR (Address Space Layout Randomization) — randomizes base addresses of stack, heap, and libraries making exploitation non-deterministic; NX/DEP (No-Execute / Data Execution Prevention) — marks stack and heap as non-executable, forcing Return-Oriented Programming (ROP); SafeStack, Control Flow Integrity (CFI). Bypasses exist for each defense, so defense-in-depth is essential.",
        "tags": ["buffer-overflow", "exploitation", "memory-safety", "binary-exploitation"],
    },
    {
        "q": "What is SSRF (Server-Side Request Forgery) and how do you exploit and mitigate it?",
        "a": "SSRF is a vulnerability where an attacker causes the server to make HTTP requests to an attacker-controlled or internal destination. Exploitation: if a web app fetches URLs supplied by users (e.g., image preview, webhook, PDF generator), an attacker can supply internal addresses like http://169.254.169.254/latest/meta-data/ (AWS IMDS) to steal cloud credentials, or http://localhost:6379/ to interact with Redis. Blind SSRF uses out-of-band channels (DNS lookups via Burp Collaborator). SSRF in cloud environments can lead to full account takeover if IMDSv1 is enabled. Mitigations: (1) Allowlist outbound URLs/IPs rather than denying, (2) Block RFC-1918 and link-local ranges at the application layer, (3) Use IMDSv2 (token-required requests) on AWS EC2, (4) Disable URL redirects in HTTP clients, (5) Resolve DNS and validate the resolved IP before connecting, (6) WAF rules for common SSRF payloads.",
        "tags": ["ssrf", "web-security", "owasp", "cloud-security"],
    },
    {
        "q": "Explain Pass-the-Hash (PtH) attacks and how to defend against them.",
        "a": "Pass-the-Hash is an attack where the adversary uses a captured NTLM password hash directly for authentication without cracking it to plaintext. Since NTLM authentication uses the hash itself as a credential, possession of the hash is sufficient. Attack flow: (1) Gain initial foothold, (2) Dump NTLM hashes from LSASS memory (Mimikatz sekurlsa::logonpasswords) or SAM database (secretsdump), (3) Use hash for lateral movement with tools like CrackMapExec, Impacket's psexec.py, or Evil-WinRM. Defenses: (1) Enable Windows Credential Guard to protect LSASS, (2) Disable NTLM and enforce Kerberos, (3) Enable Protected Users security group for sensitive accounts, (4) Implement LAPS (Local Administrator Password Solution) to use unique local admin passwords per machine, (5) Tiered administration model — domain admins never log into workstations, (6) Detect with alerts on unusual NTLM authentication or credential access events (Event ID 4624 Type 3).",
        "tags": ["lateral-movement", "active-directory", "windows", "credential-access", "mitre"],
    },
    {
        "q": "What is DNS over HTTPS (DoH) and what are its security implications?",
        "a": "DNS over HTTPS (DoH) encapsulates DNS queries inside HTTPS (port 443) rather than sending them as plaintext UDP/TCP (port 53). Security benefits: prevents DNS eavesdropping by ISPs or on-path attackers; prevents DNS hijacking on untrusted networks; circumvents DNS-based censorship and filtering. Security concerns: DoH bypasses enterprise DNS sinkholes and security monitoring tools that rely on DNS visibility — malware increasingly uses DoH to communicate with C2 infrastructure (e.g., Godlua backdoor). Enterprise defenses: block DoH providers (8.8.8.8, 1.1.1.1 port 443 DNS queries) and force all DNS through the corporate resolver; use a DoH-compatible enterprise DNS server that maintains visibility; monitor for dns-over-https traffic using deep packet inspection or JA3 fingerprinting.",
        "tags": ["dns", "protocols", "network-security", "privacy"],
    },
    {
        "q": "How do you perform a JWT (JSON Web Token) security assessment?",
        "a": "JWT security testing covers several vulnerability classes: (1) Algorithm confusion (alg:none) — change alg header to 'none' and strip the signature; vulnerable servers accept unsigned tokens. (2) RS256 to HS256 confusion — if the server accepts both, sign with the public key using HS256 (treating it as an HMAC secret). (3) Weak secret — brute-force HMAC secrets offline using hashcat or jwt_tool ('hashcat -a 0 -m 16500 token.jwt wordlist.txt'). (4) kid header injection — if the kid header is used in a SQL or file path query unsanitized, SQLi or path traversal is possible. (5) jwku header injection — supply attacker-controlled JWKS endpoint. (6) Claim validation — verify exp, nbf, aud, iss are properly validated. Tools: jwt.io (inspection), jwt_tool (testing), Burp JWT Editor extension. Mitigations: pin algorithm explicitly in code; use strong HMAC secrets (256+ bits); validate all claims.",
        "tags": ["jwt", "authentication", "web-security", "api-security"],
    },
    {
        "q": "What is Kerberoasting and how do you defend against it?",
        "a": "Kerberoasting exploits the Kerberos ticket-granting system to offline-crack service account passwords. In Kerberos, any authenticated domain user can request a TGS (service ticket) for any SPN (Service Principal Name). The TGS is encrypted with the service account's NTLM hash. Attackers request tickets for accounts with SPNs (GetUserSPNs.py or Rubeus.exe kerberoast), then crack the tickets offline with hashcat (mode -m 13100). Success gives the service account plaintext password, often privileged. Defenses: (1) Use Group Managed Service Accounts (gMSA) — 240-char auto-rotating passwords resistant to cracking, (2) Ensure all service accounts have passwords >25 characters, (3) Audit SPNs and remove unnecessary ones, (4) Detect with honeypot SPN accounts — alert on any TGS requests for them, (5) Monitor Event ID 4769 for unusual TGS requests, (6) AES-only encryption for service accounts reduces crackability.",
        "tags": ["kerberoasting", "active-directory", "credential-access", "windows", "mitre"],
    },
    {
        "q": "Describe the MITRE ATT&CK lifecycle for a ransomware attack.",
        "a": "A modern ransomware attack follows several ATT&CK tactics: (1) Initial Access (TA0001) — typically via spearphishing attachment (T1566.001), exposed RDP (T1133), or VPN vulnerability exploitation. (2) Execution (TA0002) — PowerShell (T1059.001), malicious macro, or direct binary execution. (3) Persistence (TA0003) — scheduled task (T1053.005), registry run key (T1547.001). (4) Defense Evasion (TA0005) — disabling Windows Defender (T1562.001), process injection (T1055), timestomping. (5) Credential Access (TA0006) — Mimikatz/LSASS dump (T1003.001), Kerberoasting (T1558.003). (6) Discovery (TA0007) — network scanning, Active Directory enumeration (T1018, T1069). (7) Lateral Movement (TA0008) — PsExec, WMI, SMB (T1021.002). (8) Exfiltration (TA0010) — data staging and transfer before encryption (double extortion). (9) Impact (TA0040) — file encryption (T1486), shadow copy deletion (T1490), ransom note deployment.",
        "tags": ["ransomware", "mitre-attack", "incident-response", "threat-modeling"],
    },
    {
        "q": "What is a supply chain attack and what are notable examples?",
        "a": "A supply chain attack compromises software, hardware, or services before they reach the end user, by targeting vendors, build systems, update mechanisms, or dependencies. The attacker poisons a trusted component that is then distributed to victims automatically. Notable examples: (1) SolarWinds (2020) — attackers inserted a backdoor (SUNBURST) into SolarWinds Orion software updates, affecting ~18,000 organizations including US government agencies; the build process itself was compromised. (2) XZ Utils (2024) — a malicious maintainer added a backdoor into the xz compression library targeting sshd on systemd-based Linux systems. (3) event-stream npm package (2018) — maintainership transfer led to malicious code targeting cryptocurrency wallets. (4) ASUS Live Update (2019, ShadowHammer) — legitimate ASUS update servers used to distribute malware. Defenses: software bill of materials (SBOM), reproducible builds, dependency pinning with hash verification, code signing with hardware HSMs, and privileged code review for critical dependencies.",
        "tags": ["supply-chain", "apt", "software-security", "solarwinds"],
    },
    {
        "q": "How does ARP spoofing work and how can it be detected/prevented?",
        "a": "ARP spoofing exploits the stateless nature of the ARP protocol: any host can broadcast an ARP reply claiming ownership of any IP address, and receiving hosts update their ARP cache unconditionally. Attack: attacker sends gratuitous ARP replies associating their MAC address with the gateway's IP, causing all traffic destined for the gateway to flow through the attacker's machine (MITM). Tools: arpspoof (dsniff), Bettercap, Scapy. Once in-path, attacker can sniff credentials, strip TLS (SSLstrip), inject content, or perform session hijacking. Detection: ARP watch tools (arpwatch), IDS rules for duplicate ARP replies, anomaly detection on ARP traffic patterns. Prevention: (1) Dynamic ARP Inspection (DAI) on managed switches — validates ARP packets against DHCP snooping binding table, (2) Static ARP entries for critical hosts, (3) HTTPS everywhere and HSTS preloading (limits impact even if intercepted), (4) 802.1X port-based authentication.",
        "tags": ["arp-spoofing", "mitm", "network-security", "layer-2"],
    },
    {
        "q": "What are the phases of incident response and key actions in each?",
        "a": "NIST SP 800-61 defines four phases: (1) Preparation — build IR capability before incidents occur: deploy SIEM, EDR, and log aggregation; create IR playbooks; establish communication plans; run tabletop exercises; maintain an asset inventory. (2) Detection & Analysis — identify and validate the incident: correlate alerts from SIEM; perform triage to confirm true positive; determine scope (affected systems, accounts, data); assign severity; document timeline. (3) Containment, Eradication & Recovery — Containment: isolate affected systems (network quarantine, account lockout), capture forensic images before remediation; Short-term containment limits immediate damage; Long-term containment implements temporary fixes while preparing for eradication. Eradication: remove malware, close access vectors, patch vulnerabilities; audit for persistence mechanisms. Recovery: restore from clean backups, monitor closely post-recovery, validate integrity. (4) Post-Incident Activity — conduct lessons learned (blameless postmortem); update detection rules, playbooks, and defenses; report to regulators if required (GDPR 72-hour notification). Key metrics: MTTD (mean time to detect), MTTR (mean time to respond).",
        "tags": ["incident-response", "dfir", "soc", "nist"],
    },
]


# ─────────────────────────────────────────────────────────────
# SOURCE 5: NSL-KDD NETWORK INTRUSION DATASET
# ─────────────────────────────────────────────────────────────

NSL_KDD_LABEL_MAP = {
    "normal": 0,
    "back": 1, "land": 1, "neptune": 1, "pod": 1, "smurf": 1, "teardrop": 1,
    "apache2": 1, "udpstorm": 1, "processtable": 1, "mailbomb": 1,
    "ipsweep": 2, "nmap": 2, "portsweep": 2, "satan": 2, "mscan": 2, "saint": 2,
    "ftp_write": 3, "guess_passwd": 3, "imap": 3, "multihop": 3, "phf": 3,
    "spy": 3, "warezclient": 3, "warezmaster": 3, "sendmail": 3, "named": 3,
    "snmpgetattack": 3, "snmpguess": 3, "xlock": 3, "xsnoop": 3, "httptunnel": 3,
    "buffer_overflow": 4, "loadmodule": 4, "perl": 4, "rootkit": 4,
    "ps": 4, "sqlattack": 4, "xterm": 4, "worm": 4,
}

NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]

NSL_KDD_URLS = {
    "train": "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt",
    "test":  "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt",
}


class NSLKDDCollector:
    """
    Downloads and parses the NSL-KDD network intrusion detection dataset.
    Each record has 41 network-connection features plus a 5-class attack label.
    Saved to nsl_kdd.jsonl for preprocessing by data/preprocessor.py.
    """

    def __init__(self):
        self.session = RateLimitedSession(requests_per_second=2.0)

    def collect(self, output_dir: str) -> int:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "nsl_kdd.jsonl")
        records = []

        for split, url in NSL_KDD_URLS.items():
            print(f"  Downloading NSL-KDD {split} split...")
            try:
                resp = self.session.get(url)
                lines = resp.text.strip().splitlines()
            except Exception as e:
                logger.error(f"Failed to download NSL-KDD {split}: {e}")
                continue

            for line in tqdm(lines, desc=f"  NSL-KDD {split}"):
                parts = line.strip().split(",")
                if len(parts) < 42:
                    continue
                features = {col: parts[i] for i, col in enumerate(NSL_KDD_COLUMNS) if i < len(parts)}
                raw_label = parts[41].strip().rstrip(".")
                label_id = NSL_KDD_LABEL_MAP.get(raw_label.lower(), 0)
                records.append({
                    "split": split,
                    "features": features,
                    "label": label_id,
                    "raw_label": raw_label,
                })

        if records:
            with open(output_path, "w") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
            print(f"  ✓ NSL-KDD: {len(records):,} records → {output_path}")

        return len(records)


def get_synthetic_samples() -> Generator:
    for i, item in enumerate(SYNTHETIC_QA):
        yield QASample(
            question=item["q"],
            answer=item["a"],
            source="synthetic",
            tags=item["tags"],
            difficulty="hard",
            verified=True,
        )


# ─────────────────────────────────────────────────────────────
# MAIN COLLECTION PIPELINE
# ─────────────────────────────────────────────────────────────

def save_jsonl(samples: list, path: str):
    dir_ = os.path.dirname(path)
    if dir_:
        os.makedirs(dir_, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(asdict(s) if hasattr(s, '__dataclass_fields__') else s) + "\n")
    print(f"  ✓ {len(samples):,} samples → {path}")


def collect_all(config: dict, formats: list = ["instruction", "chat"]) -> dict:
    """
    Run all configured data collection pipelines.
    Returns dict mapping source_name -> list of QASamples.
    """
    sources_cfg = config["data"]["sources"]
    raw_dir = config["data"]["raw_dir"]
    all_samples: dict[str, list] = {}

    print(f"\n{'═'*56}")
    print("  CyberMind Data Collection")
    print(f"{'═'*56}\n")

    # ── Synthetic (always first — guaranteed quality) ─────────
    if sources_cfg.get("synthetic_qa", {}).get("enabled", True):
        samples = list(get_synthetic_samples())
        all_samples["synthetic"] = samples
        save_jsonl(
            [s.to_instruction_format() for s in samples],
            f"{raw_dir}/synthetic_instruction.jsonl"
        )
        print(f"  Synthetic Q&A: {len(samples)} expert-verified samples\n")

    # ── NVD CVEs ──────────────────────────────────────────────
    nvd_cfg = sources_cfg.get("nvd_cves", {})
    if nvd_cfg.get("enabled", True):
        collector = NVDCollector(api_key=os.environ.get("NVD_API_KEY"))
        samples = list(collector.collect(
            max_records=nvd_cfg.get("max_records", 2000),
            start_year=nvd_cfg.get("start_year", 2020),
        ))
        all_samples["nvd"] = samples
        save_jsonl(
            [s.to_instruction_format() for s in samples],
            f"{raw_dir}/nvd_instruction.jsonl"
        )
        print(f"  NVD CVEs collected: {len(samples):,}\n")

    # ── MITRE ATT&CK ──────────────────────────────────────────
    mitre_cfg = sources_cfg.get("mitre_attack", {})
    if mitre_cfg.get("enabled", True):
        collector = MITRECollector()
        samples = list(collector.collect(
            include_subtechniques=mitre_cfg.get("include_subtechniques", True)
        ))
        all_samples["mitre"] = samples
        save_jsonl(
            [s.to_instruction_format() for s in samples],
            f"{raw_dir}/mitre_instruction.jsonl"
        )
        print(f"  MITRE ATT&CK collected: {len(samples):,}\n")

    # ── Stack Exchange ────────────────────────────────────────
    se_cfg = sources_cfg.get("secstack_exchange", {})
    if se_cfg.get("enabled", True):
        collector = StackExchangeCollector(api_key=os.environ.get("SE_API_KEY"))
        samples = list(collector.collect(
            max_posts=se_cfg.get("max_posts", 2000),
        ))
        all_samples["stackexchange"] = samples
        save_jsonl(
            [s.to_instruction_format() for s in samples],
            f"{raw_dir}/se_instruction.jsonl"
        )
        print(f"  Stack Exchange collected: {len(samples):,}\n")

    # ── NSL-KDD (tabular — not merged into LM data) ───────────
    nsl_cfg = sources_cfg.get("nsl_kdd", {})
    if nsl_cfg.get("enabled", True):
        nsl_collector = NSLKDDCollector()
        nsl_count = nsl_collector.collect(raw_dir)
        print(f"  NSL-KDD collected: {nsl_count:,} records\n")

    # ── Merge all into combined training files ────────────────
    all_instruction, all_chat = [], []
    for source_samples in all_samples.values():
        for s in source_samples:
            all_instruction.append(s.to_instruction_format())
            all_chat.append(s.to_chat_format())

    save_jsonl(all_instruction, f"{raw_dir}/all_instruction.jsonl")
    save_jsonl(all_chat, f"{raw_dir}/all_chat.jsonl")

    total = sum(len(v) for v in all_samples.values())
    print(f"\n{'═'*56}")
    print(f"  Total samples collected: {total:,}")
    print(f"  Combined files saved to {raw_dir}/")
    print(f"{'═'*56}\n")

    return all_samples


if __name__ == "__main__":
    import yaml
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)
    collect_all(cfg)
