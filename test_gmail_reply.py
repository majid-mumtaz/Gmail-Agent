import unittest
import os
import json
from pydantic import ValidationError
from gmail_reply import SimpleVectorDB, EmailReplyDraft, plan_node, reflect_node, respond_node

class TestLangGraphAgent(unittest.TestCase):

    def setUp(self):
        self.db_file = "test_vector_store.json"
        if os.path.exists(self.db_file):
            os.remove(self.db_file)
            
    def tearDown(self):
        if os.path.exists(self.db_file):
            os.remove(self.db_file)

    def test_simple_vector_db_operations(self):
        db = SimpleVectorDB(filename=self.db_file)
        
        # Test empty search
        results = db.search([0.1, 0.2], top_k=1)
        self.assertEqual(len(results), 0)
        
        # Add items
        db.add_item("Memory 1", [1.0, 0.0, 0.0])
        db.add_item("Memory 2", [0.0, 1.0, 0.0])
        
        self.assertEqual(len(db.db), 2)
        
        # Test cosine similarity matching
        # Query closest to Memory 1
        results = db.search([0.9, 0.1, 0.0], top_k=1)
        self.assertEqual(len(results), 1)
        similarity, text = results[0]
        self.assertEqual(text, "Memory 1")
        self.assertTrue(similarity > 0.8)
        
        # Query closest to Memory 2
        results = db.search([0.1, 0.9, 0.0], top_k=1)
        self.assertEqual(len(results), 1)
        similarity, text = results[0]
        self.assertEqual(text, "Memory 2")

    def test_pydantic_schema_validation(self):
        # Valid draft
        try:
            draft = EmailReplyDraft(
                to_email="test@mcryptogeeks.com",
                from_email="zafarw305@gmail.com",
                subject="Re: Important Update",
                body="Hello, thanks for the update.",
                thread_id="thread_12345",
                in_reply_to="<message_id_123@mcryptogeeks.com>"
            )
            self.assertEqual(draft.to_email, "test@mcryptogeeks.com")
        except ValidationError as e:
            self.fail(f"Pydantic validation failed on valid inputs: {e}")

    def test_plan_node(self):
        # Test plan formulation when email is not fetched
        state = {
            "input": "Read Gmail email coming from mcryptogeeks.com and draft a reply.",
            "email_context": None,
            "feedback": "",
            "reflection_count": 0
        }
        res = plan_node(state)
        self.assertIn("Fetch the latest email", res["plan"])
        self.assertEqual(res["reflection_count"], 0)

        # Test plan formulation when email is fetched but no draft exists
        state_with_email = {
            "input": "Read Gmail email coming from mcryptogeeks.com and draft a reply.",
            "email_context": {"from": "mmumtaz@mcryptogeeks.com", "subject": "Hello", "body": "test body", "thread_id": "123", "message_id": "<456>"},
            "feedback": "",
            "reflection_count": 0
        }
        res_with_email = plan_node(state_with_email)
        self.assertIn("Generate/refine draft body", res_with_email["plan"])

    def test_respond_node(self):
        # Respond when successful draft exists
        state = {
            "draft": {
                "to_email": "sender@mcryptogeeks.com",
                "from_email": "zafarw305@gmail.com",
                "subject": "Re: Test Subject",
                "body": "This is a response draft.",
                "thread_id": "th123",
                "in_reply_to": "msg123"
            },
            "feedback": "",
            "email_context": {"from": "sender@mcryptogeeks.com"},
            "reflection_count": 0
        }
        res = respond_node(state)
        self.assertIn("DRAFTED REPLY", res["response"])
        self.assertIn("This is a response draft.", res["response"])

if __name__ == '__main__':
    unittest.main()
