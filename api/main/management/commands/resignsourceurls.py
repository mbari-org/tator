import base64
import csv
import hashlib
import hmac
import logging
import os
from datetime import datetime, timezone
from urllib.parse import parse_qs, unquote, urlencode, urlparse, urlunparse

from django.core.management.base import BaseCommand, CommandError
from django.db import connection, transaction

logger = logging.getLogger(__name__)

# Path-style SigV2 URL: https://host/bucket/key?AWSAccessKeyId=...&Signature=...&Expires=...
SIGV2_QUERY_KEYS = {"AWSAccessKeyId", "Signature", "Expires"}
DEFAULT_OLD_HOST = "s3.us-west-2.amazonaws.com"
DEFAULT_NEW_HOST = "mantis.shore.mbari.org"
DEFAULT_BATCH_SIZE = 500


def sign_sigv2(secret_key: str, method: str, expires: str, canonical_resource: str) -> str:
    """
    Compute an AWS Signature Version 2 signature (base64 HMAC-SHA1).

    StringToSign =
        HTTP-Verb + "\\n" +
        Content-MD5 + "\\n" +
        Content-Type + "\\n" +
        Expires + "\\n" +
        CanonicalizedResource
    """
    string_to_sign = f"{method}\n\n\n{expires}\n{canonical_resource}"
    digest = hmac.new(
        secret_key.encode("utf-8"),
        string_to_sign.encode("utf-8"),
        hashlib.sha1,
    ).digest()
    return base64.b64encode(digest).decode("ascii")


def parse_sigv2_source_url(url: str):
    """
    Parse a path-style SigV2 presigned URL into components.

    Returns None if the URL is not a recognizable SigV2 source_url.
    """
    if not url:
        return None

    parsed = urlparse(url)
    if not parsed.scheme or not parsed.netloc or not parsed.path:
        return None

    qs = parse_qs(parsed.query, keep_blank_values=True)
    if not SIGV2_QUERY_KEYS.issubset(qs.keys()):
        return None

    # Reject SigV4-looking URLs that also happen to have these keys.
    if any(k.startswith("X-Amz-") for k in qs):
        return None

    access_key = qs["AWSAccessKeyId"][0]
    signature = unquote(qs["Signature"][0]).strip()
    expires = qs["Expires"][0].strip()

    # Path-style: /<bucket>/<key...>
    path = parsed.path.lstrip("/")
    if "/" not in path:
        return None
    bucket, key = path.split("/", 1)
    if not bucket or not key:
        return None

    canonical_resource = f"/{bucket}/{key}"
    return {
        "scheme": parsed.scheme,
        "netloc": parsed.netloc,
        "path": parsed.path,
        "bucket": bucket,
        "key": key,
        "canonical_resource": canonical_resource,
        "access_key": access_key,
        "signature": signature,
        "expires": expires,
        "extra_query": {k: v for k, v in qs.items() if k not in SIGV2_QUERY_KEYS},
    }


def rewrite_object_key(key: str, old_bucket: str, new_bucket: str) -> str:
    """
    Rewrite object key when storage migrated buckets.

    Example: tator-mantis/_uploads/... -> abyss/_uploads/...
    """
    old_prefix = f"{old_bucket}/"
    if key.startswith(old_prefix):
        return f"{new_bucket}/" + key[len(old_prefix) :]
    return key


def rebuild_sigv2_url(
    parts: dict,
    new_host: str,
    new_bucket: str,
    new_key: str,
    new_access_key: str,
    new_signature: str,
) -> str:
    """Rebuild a path-style SigV2 URL with new host/bucket/key/credentials."""
    pairs = [
        ("AWSAccessKeyId", new_access_key),
        ("Signature", new_signature),
        ("Expires", parts["expires"]),
    ]
    for key, values in parts.get("extra_query", {}).items():
        if values:
            pairs.append((key, values[0]))

    new_path = f"/{new_bucket}/{new_key}"
    return urlunparse(
        (parts["scheme"], new_host, new_path, "", urlencode(pairs), "")
    )


def migrate_source_url(
    url: str,
    new_host: str,
    old_bucket: str,
    new_bucket: str,
    new_access_key: str,
    new_secret_key: str,
    method: str = "GET",
):
    """
    Rewrite host/bucket/key and re-sign a SigV2 source_url.

    Returns (new_url, error_message). On success error_message is None.
    """
    parts = parse_sigv2_source_url(url)
    if parts is None:
        return None, "not a recognizable SigV2 source_url"

    if parts["bucket"] != old_bucket:
        return None, f"bucket {parts['bucket']!r} != expected {old_bucket!r}"

    new_key = rewrite_object_key(parts["key"], old_bucket, new_bucket)
    canonical_resource = f"/{new_bucket}/{new_key}"

    try:
        new_signature = sign_sigv2(
            new_secret_key,
            method,
            parts["expires"],
            canonical_resource,
        )
    except Exception as exc:  # noqa: BLE001 - surface signing failures per row
        return None, f"signing failed: {exc}"

    return (
        rebuild_sigv2_url(
            parts,
            new_host=new_host,
            new_bucket=new_bucket,
            new_key=new_key,
            new_access_key=new_access_key,
            new_signature=new_signature,
        ),
        None,
    )


class Command(BaseCommand):
    help = (
        "Rewrite Media.source_url from AWS S3 to Qumulo (host + bucket + key "
        "prefix) and re-sign SigV2 query params. Dry-run by default; pass "
        "--apply to write updates."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--old-access-key",
            required=True,
            help="Existing AWSAccessKeyId value to match in source_url.",
        )
        parser.add_argument(
            "--new-access-key",
            required=True,
            help="Replacement AWSAccessKeyId to write into source_url.",
        )
        parser.add_argument(
            "--secret-env",
            default="QUMULO_SECRET_ACCESS_KEY",
            help=(
                "Environment variable holding the new secret access key "
                "(default: QUMULO_SECRET_ACCESS_KEY). Never pass the secret on the CLI."
            ),
        )
        parser.add_argument(
            "--old-host",
            default=DEFAULT_OLD_HOST,
            help=f"Old host substring to match (default: {DEFAULT_OLD_HOST}).",
        )
        parser.add_argument(
            "--new-host",
            default=DEFAULT_NEW_HOST,
            help=f"Replacement host (default: {DEFAULT_NEW_HOST}).",
        )
        parser.add_argument(
            "--old-bucket",
            default="tator-mantis",
            help="Old path-style bucket to match/replace (default: tator-mantis).",
        )
        parser.add_argument(
            "--new-bucket",
            default="abyss",
            help="Replacement path-style bucket (default: abyss).",
        )
        parser.add_argument(
            "--method",
            default="GET",
            choices=["GET", "PUT", "HEAD"],
            help="HTTP verb used when the original URL was signed (default: GET).",
        )
        parser.add_argument(
            "--batch-size",
            type=int,
            default=DEFAULT_BATCH_SIZE,
            help=f"Rows per UPDATE batch when applying (default: {DEFAULT_BATCH_SIZE}).",
        )
        parser.add_argument(
            "--backup-csv",
            default=None,
            help=(
                "Path to write id,old_source_url,new_source_url CSV. "
                "Defaults automatically with --apply unless --no-backup is set."
            ),
        )
        parser.add_argument(
            "--no-backup",
            action="store_true",
            help="Skip CSV backup (not recommended for production).",
        )
        parser.add_argument(
            "--sql-out",
            default=None,
            help="Optional path to write reviewable UPDATE statements (dry-run).",
        )
        parser.add_argument(
            "--sample",
            type=int,
            default=5,
            help="Number of before/after examples to print (default: 5).",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=None,
            help="Optional max number of matching rows to process (for testing).",
        )
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Actually UPDATE main_media.source_url. Without this flag, dry-run only.",
        )

    def handle(self, *args, **options):
        old_access_key = options["old_access_key"]
        new_access_key = options["new_access_key"]
        secret_env = options["secret_env"]
        old_host = options["old_host"]
        new_host = options["new_host"]
        old_bucket = options["old_bucket"]
        new_bucket = options["new_bucket"]
        method = options["method"]
        batch_size = options["batch_size"]
        apply = options["apply"]
        sample_n = options["sample"]
        limit = options["limit"]
        backup_csv = options["backup_csv"]
        no_backup = options["no_backup"]
        sql_out = options["sql_out"]

        new_secret_key = os.environ.get(secret_env)
        if not new_secret_key:
            raise CommandError(
                f"Secret access key not found in environment variable {secret_env!r}. "
                f"Export it before running, e.g. export {secret_env}='...'"
            )

        if apply and not no_backup and not backup_csv:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup_csv = f"source_url_backup_{stamp}.csv"
            self.stdout.write(
                self.style.WARNING(f"--apply without --backup-csv; using {backup_csv}")
            )

        self.stdout.write(
            "Migration map:\n"
            f"  host:   {old_host} -> {new_host}\n"
            f"  bucket: {old_bucket} -> {new_bucket}\n"
            f"  key:    {old_bucket}/... -> {new_bucket}/...\n"
            f"  access: {old_access_key} -> {new_access_key}"
        )

        rows = self._fetch_candidates(old_access_key, old_host, old_bucket, limit)
        self.stdout.write(f"Matched {len(rows)} candidate row(s).")

        planned = []
        skipped = []
        for media_id, source_url in rows:
            new_url, err = migrate_source_url(
                source_url,
                new_host=new_host,
                old_bucket=old_bucket,
                new_bucket=new_bucket,
                new_access_key=new_access_key,
                new_secret_key=new_secret_key,
                method=method,
            )
            if err:
                skipped.append((media_id, source_url, err))
                continue
            if new_url == source_url:
                skipped.append((media_id, source_url, "already up to date"))
                continue
            if old_access_key not in source_url:
                skipped.append((media_id, source_url, "old access key not in URL"))
                continue
            planned.append((media_id, source_url, new_url))

        self.stdout.write(f"Will update: {len(planned)}")
        self.stdout.write(f"Skipped:     {len(skipped)}")
        if skipped:
            for media_id, source_url, err in skipped[: min(10, len(skipped))]:
                self.stdout.write(f"  skip id={media_id}: {err}")
            if len(skipped) > 10:
                self.stdout.write(f"  ... and {len(skipped) - 10} more")

        for media_id, old_url, new_url in planned[:sample_n]:
            self.stdout.write("")
            self.stdout.write(f"id={media_id}")
            self.stdout.write(f"  OLD: {old_url}")
            self.stdout.write(f"  NEW: {new_url}")

        if sql_out and planned:
            self._write_sql_preview(sql_out, planned)
            self.stdout.write(self.style.SUCCESS(f"Wrote SQL preview to {sql_out}"))

        if not apply:
            self.stdout.write(
                self.style.WARNING(
                    "Dry-run complete. Re-run with --apply to write updates "
                    "(after reviewing samples / SQL preview)."
                )
            )
            return

        if not planned:
            self.stdout.write(self.style.SUCCESS("Nothing to apply."))
            return

        if backup_csv:
            self._write_backup_csv(backup_csv, planned)
            self.stdout.write(self.style.SUCCESS(f"Wrote backup CSV to {backup_csv}"))

        updated = self._apply_updates(planned, batch_size)
        self.stdout.write(self.style.SUCCESS(f"Updated {updated} row(s)."))

        remaining = self._count_remaining(old_access_key, old_host, old_bucket)
        self.stdout.write(f"Rows still matching old host/bucket/access pattern: {remaining}")
        if remaining and limit is None:
            self.stdout.write(
                self.style.WARNING(
                    "Some matching rows remain (skipped or concurrent inserts). "
                    "Inspect skipped list / re-run dry-run."
                )
            )

    def _fetch_candidates(self, old_access_key, old_host, old_bucket, limit):
        like_host = f"%{old_host}%"
        like_key = f"%AWSAccessKeyId={old_access_key}%"
        like_bucket = f"%/{old_bucket}/%"
        sql = """
            SELECT id, source_url
            FROM main_media
            WHERE source_url IS NOT NULL
              AND source_url LIKE %s
              AND source_url LIKE %s
              AND source_url LIKE %s
            ORDER BY id
        """
        params = [like_host, like_key, like_bucket]
        if limit is not None:
            sql = sql.replace("ORDER BY id", "ORDER BY id LIMIT %s")
            params.append(limit)

        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            return cursor.fetchall()

    def _count_remaining(self, old_access_key, old_host, old_bucket):
        like_host = f"%{old_host}%"
        like_key = f"%AWSAccessKeyId={old_access_key}%"
        like_bucket = f"%/{old_bucket}/%"
        sql = """
            SELECT COUNT(*)
            FROM main_media
            WHERE source_url IS NOT NULL
              AND source_url LIKE %s
              AND source_url LIKE %s
              AND source_url LIKE %s
        """
        with connection.cursor() as cursor:
            cursor.execute(sql, [like_host, like_key, like_bucket])
            return cursor.fetchone()[0]

    def _write_backup_csv(self, path, planned):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["id", "old_source_url", "new_source_url"])
            for media_id, old_url, new_url in planned:
                writer.writerow([media_id, old_url, new_url])

    def _write_sql_preview(self, path, planned):
        # Preview only — apply path uses parameterized executes.
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("-- Preview only. Do not paste secrets into this file.\n")
            fh.write("BEGIN;\n")
            for media_id, _old_url, new_url in planned:
                escaped = new_url.replace("'", "''")
                fh.write(
                    f"UPDATE main_media SET source_url = '{escaped}' "
                    f"WHERE id = {int(media_id)};\n"
                )
            fh.write("COMMIT;\n")

    def _apply_updates(self, planned, batch_size):
        updated = 0
        with transaction.atomic():
            with connection.cursor() as cursor:
                for i in range(0, len(planned), batch_size):
                    batch = planned[i : i + batch_size]
                    for media_id, old_url, new_url in batch:
                        cursor.execute(
                            """
                            UPDATE main_media
                            SET source_url = %s
                            WHERE id = %s AND source_url = %s
                            """,
                            [new_url, media_id, old_url],
                        )
                        updated += cursor.rowcount
                    logger.info(
                        "Applied batch ending at offset %s (%s rows this batch)",
                        i + len(batch),
                        len(batch),
                    )
        return updated
