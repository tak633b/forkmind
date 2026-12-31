#!/usr/bin/env python3
"""Unit tests for ForkMind Phase 1 memory safety, ontology truth states, sleep hygiene, and BrainVault."""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from brain_vault import VAULT_CATEGORIES, BrainVault
from memory_safety import (
    TRUTH_RANK,
    TRUTH_STATES,
    is_background_origin,
    normalize_truth_state,
    scrub_secrets,
)
from memory_sleep import MemTSleepManager
from ontology_sqlite import OntologySQLiteStore


class TestMemorySafety(unittest.TestCase):
    def test_truth_states_and_normalization(self):
        self.assertEqual(
            TRUTH_STATES,
            ("hypothesis", "observed", "verified", "disputed", "obsolete", "archived"),
        )
        self.assertEqual(
            TRUTH_RANK,
            {
                "verified": 5,
                "observed": 4,
                "hypothesis": 3,
                "disputed": 2,
                "obsolete": 1,
                "archived": 0,
            },
        )
        self.assertEqual(normalize_truth_state("VERIFIED "), "verified")
        self.assertEqual(normalize_truth_state("hypothesis"), "hypothesis")
        self.assertEqual(normalize_truth_state(""), "observed")
        self.assertEqual(normalize_truth_state("unknown_state"), "observed")

    def test_background_origin(self):
        for orig in ("background", "sleep", "dream", "meditate", "ruminate", "  DREAM "):
            self.assertTrue(is_background_origin(orig), orig)
        for orig in ("user", "tool", "assistant", "system", "", None):
            self.assertFalse(is_background_origin(orig), repr(orig))

    def test_scrub_secrets_patterns_and_exclusions(self):
        pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAtoken12345\n-----END RSA PRIVATE KEY-----"
        sample = (
            "openai=sk-AbCdEfGhIjKlMnOpQrSt1234 "
            "gh=ghp_1234567890abcdefghij1234567890 "
            "hf=hf_abcdefghijklmnopqrstuvwxyz1234 "
            "gcp=AIzaSyDaB1234567890abcdefghij1234567890 "
            "slack=xoxb-1234567890-abcdef123456 "
            "aws=AKIAIOSFODNN7EXAMPLE "
            "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.def "
            "password=super_secret_pw "
            "api_key='my_api_secret_val' "
            "token=tok_val_999 "
            "raw=K7mP2xQ9vL4nR8wZ3jF6tY1cB5hN0dG "
            "url=https://example.com/docs/very_long_endpoint_path_with_MixedCase_123 "
            "path=/Users/dev/workspace/project_alpha/long_module_filename_12345.py "
            f"{pem}"
        )
        scrubbed, count = scrub_secrets(sample)
        self.assertGreaterEqual(count, 10)
        for leaked in (
            "sk-AbCdEfGhIjKlMnOpQrSt1234",
            "ghp_1234567890abcdefghij1234567890",
            "hf_abcdefghijklmnopqrstuvwxyz1234",
            "AIzaSyDaB1234567890abcdefghij1234567890",
            "xoxb-1234567890-abcdef123456",
            "AKIAIOSFODNN7EXAMPLE",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
            "super_secret_pw",
            "my_api_secret_val",
            "tok_val_999",
            "K7mP2xQ9vL4nR8wZ3jF6tY1cB5hN0dG",
            "BEGIN RSA PRIVATE KEY",
        ):
            self.assertNotIn(leaked, scrubbed)

        # URLs and file paths must remain unredacted
        self.assertIn("https://example.com/docs/very_long_endpoint_path_with_MixedCase_123", scrubbed)
        self.assertIn("/Users/dev/workspace/project_alpha/long_module_filename_12345.py", scrubbed)

        # Idempotent
        scrubbed2, count2 = scrub_secrets(scrubbed)
        self.assertEqual(scrubbed2, scrubbed)
        self.assertEqual(count2, 0)


class TestOntologyPhase1(unittest.TestCase):
    def test_migration_scrubbing_truth_state_and_prefix_split(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "legacy.sqlite3"
            # Simulate an older DB without truth_state column
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE classes (name TEXT PRIMARY KEY, parent TEXT, description TEXT);
                CREATE TABLE relations (name TEXT PRIMARY KEY, domain_class TEXT, range_class TEXT, inverse_of TEXT, is_transitive INTEGER NOT NULL DEFAULT 0, is_symmetric INTEGER NOT NULL DEFAULT 0, is_functional INTEGER NOT NULL DEFAULT 0, description TEXT);
                CREATE TABLE entities (id TEXT PRIMARY KEY, name TEXT NOT NULL, class_name TEXT NOT NULL DEFAULT 'Entity', summary TEXT NOT NULL DEFAULT '', aliases_json TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
                CREATE VIRTUAL TABLE entities_fts USING fts5(id UNINDEXED, name, class_name, summary, aliases);
                CREATE TABLE facts (id INTEGER PRIMARY KEY AUTOINCREMENT, subject_id TEXT NOT NULL, relation TEXT NOT NULL, object_id TEXT, object_literal TEXT, valid_from TEXT NOT NULL, valid_to TEXT, recorded_at TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'user', trust INTEGER NOT NULL DEFAULT 3, confidence REAL NOT NULL DEFAULT 1.0);
                """
            )
            conn.commit()
            conn.close()

            store = OntologySQLiteStore(db_path)
            # Scrubbing in upsert_entity and assert_fact
            ent = store.upsert_entity(
                "rule_safety",
                "Rule sk-AbCdEfGhIjKlMnOpQrSt1234",
                class_name="Rule",
                summary="Never expose token=my_secret_token_99",
                aliases=["ghp_1234567890abcdefghij1234567890"],
            )
            self.assertNotIn("sk-", ent["name"])
            self.assertNotIn("my_secret_token_99", ent["summary"])
            self.assertNotIn("ghp_", ent["aliases"][0])

            r1 = store.assert_fact(
                "rule_safety",
                "hasStatus",
                object_literal="Enforce xoxb-1234567890-abcdef123456 redaction",
                valid_from="2026-01-01T00:00:00Z",
                truth_state="verified",
            )
            self.assertEqual(r1["status"], "asserted")
            self.assertEqual(r1["truth_state"], "verified")

            facts = store.query_facts(subject_id="rule_safety", include_inferred=True)
            self.assertEqual(len(facts), 1)
            self.assertEqual(facts[0]["truth_state"], "verified")
            self.assertNotIn("xoxb-", facts[0]["object_literal"])

            # Hypothesis cannot supersede verified open fact
            blk = store.assert_fact(
                "rule_safety",
                "hasStatus",
                object_literal="Maybe skip redaction",
                valid_from="2026-01-02T00:00:00Z",
                truth_state="hypothesis",
            )
            self.assertEqual(blk["status"], "blocked_by_truth_state")

            # Verified/observed CAN supersede observed/verified and marks old fact obsolete
            store.upsert_entity("pref_lang", "Language Pref", class_name="Preference", summary="Output style")
            store.assert_fact("pref_lang", "hasStatus", object_literal="concise", valid_from="2026-01-01", truth_state="observed")
            r2 = store.assert_fact("pref_lang", "hasStatus", object_literal="detailed", valid_from="2026-01-05", truth_state="verified")
            self.assertEqual(r2["superseded"], 1)

            past = store.query_facts(subject_id="pref_lang", as_of="2026-01-03", include_inferred=False)
            self.assertEqual(past[0]["truth_state"], "obsolete")

            # Stable prefix invariance check
            prefix_before = store.render_stable_prefix()
            self.assertIn("[[rule_safety]]", prefix_before)
            self.assertIn("[[pref_lang]]", prefix_before)

            # Dynamic writes to Project, Task, Failure, and hypothesis facts MUST NOT change stable prefix!
            store.upsert_entity("proj_alpha", "Project Alpha", class_name="Project", summary="Build core pipeline")
            store.upsert_entity("task_1", "Implement parser", class_name="Task", summary="Pending step")
            store.upsert_entity("fail_1", "Timeout error", class_name="Failure", summary="Socket timeout")
            store.assert_fact("proj_alpha", "hasStatus", object_literal="Maybe switch scheduler", truth_state="hypothesis")
            store.assert_fact("rule_safety", "uses", object_literal="Draft check", truth_state="hypothesis")

            prefix_after = store.render_stable_prefix()
            self.assertEqual(prefix_before, prefix_after)

            # Dynamic delta cap & content check
            delta = store.render_dynamic_delta(max_bytes=512)
            self.assertLessEqual(len(delta.encode("utf-8")), 512)
            self.assertIn("[[proj_alpha]]", delta)
            self.assertIn("Counts:", delta)

            delta_tiny = store.render_dynamic_delta(max_bytes=64)
            self.assertLessEqual(len(delta_tiny.encode("utf-8")), 64)
            store.close()


class TestMemorySleepPhase1(unittest.TestCase):
    def test_scrubbing_and_anti_self_ingestion(self):
        with tempfile.TemporaryDirectory() as td:
            mgr = MemTSleepManager(td)
            res_u = mgr.add_episode("User key is sk-AbCdEfGhIjKlMnOpQrSt1234.", origin="user")
            self.assertTrue(res_u["added"])
            self.assertEqual(res_u["episode"]["origin"], "user")
            self.assertNotIn("sk-", res_u["episode"]["text"])
            self.assertGreaterEqual(mgr.stats["secrets_scrubbed"], 1)

            # Background origins must be skipped during sleep consolidation
            for bg_orig in ("background", "sleep", "dream", "meditate", "ruminate"):
                res_bg = mgr.add_episode(f"Synthetic {bg_orig} hallucination", origin=bg_orig)
                self.assertEqual(res_bg["episode"]["origin"], bg_orig)

            res_dec = mgr.upsert_decision("creds", "password=very_secret_val_123", role="user")
            self.assertEqual(res_dec["status"], "inserted")
            self.assertNotIn("very_secret_val_123", mgr.cards[0]["fact"])

            sleep_res = mgr.run_sleep()
            self.assertEqual(sleep_res["status"], "ok")
            self.assertEqual(sleep_res["episodes_consolidated"], 1)
            self.assertEqual(sleep_res["background_skipped"], 5)
            joined_facts = " ".join(c["fact"] for c in mgr.cards)
            self.assertNotIn("hallucination", joined_facts)


class TestBrainVault(unittest.TestCase):
    def test_vault_write_sync_search_and_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            vault = BrainVault(Path(td) / "vault")
            for cat in VAULT_CATEGORIES:
                self.assertTrue((vault.root_dir / cat).is_dir())

            # Hypothesis forces category="hypotheses"
            p_hyp = vault.write_note(
                category="projects",
                slug="cache_theory",
                title="Cache Theory with sk-AbCdEfGhIjKlMnOpQrSt1234",
                body="Testing token=secret_xyz_123 and link to [[kv_policy]].",
                truth_state="hypothesis",
                links=["kv_policy"],
            )
            self.assertEqual(p_hyp.parent.name, "hypotheses")
            hyp_txt = p_hyp.read_text(encoding="utf-8")
            self.assertNotIn("sk-", hyp_txt)
            self.assertNotIn("secret_xyz_123", hyp_txt)
            self.assertIn("[[kv_policy]]", hyp_txt)

            # Write verified rule and linked knowledge note
            vault.write_note(
                category="rules",
                slug="kv_policy",
                title="KV Prefix Policy",
                body="Keep verified rules immutable in prefix.",
                truth_state="verified",
            )
            vault.write_note(
                category="knowledge",
                slug="bridge_note",
                title="Bridge Architecture",
                body="Connects [[kv_policy]] with batch execution.",
                truth_state="observed",
                links=["kv_policy"],
            )

            stable_before = vault.read_stable_prefix()
            self.assertIn("[[kv_policy]]", stable_before)

            # Writing dynamic project/failure notes does not alter stable prefix
            vault.write_note(
                category="projects",
                slug="phase1_rollout",
                title="Phase 1 Rollout",
                body="Active project tracking.",
                truth_state="observed",
            )
            self.assertEqual(stable_before, vault.read_stable_prefix())

            dyn = vault.read_dynamic_index(max_bytes=256)
            self.assertLessEqual(len(dyn.encode("utf-8")), 256)
            self.assertIn("[[phase1_rollout]]", dyn)

            # Search finds direct match + wikilink neighbor boost
            hits = vault.search_notes("immutable prefix", top_k=5)
            slugs = [h["slug"] for h in hits]
            self.assertEqual(slugs[0], "kv_policy")
            self.assertIn("bridge_note", slugs)

            # Sync from OntologySQLiteStore
            store = OntologySQLiteStore(Path(td) / "ont.sqlite3")
            store.upsert_entity("proj_x", "Project X", class_name="Project", summary="Core graph")
            store.upsert_entity("rule_x", "Rule X", class_name="Rule", summary="Verify all writes")
            store.assert_fact("proj_x", "dependsOn", object_id="rule_x", truth_state="observed")
            store.assert_fact("rule_x", "hasStatus", object_literal="enforced", truth_state="verified")
            sync_res = vault.sync_from_ontology(store)
            self.assertEqual(sync_res["status"], "ok")
            self.assertEqual(sync_res["notes_written"], 2)
            idx_text = vault.index_path.read_text(encoding="utf-8")
            self.assertIn("[[proj_x]]", idx_text)
            self.assertIn("[[rule_x]]", idx_text)
            store.close()


if __name__ == "__main__":
    unittest.main()
