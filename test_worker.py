import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from worker import process, save, message


class Delivery(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.folder = Path(workspace.name) / '30fec776-4859-43bb-af5e-f7f60f445222'
        self.folder.mkdir()
        self.database = self.folder / 'state.sqlite'
        self.connection = sqlite3.connect(self.database, isolation_level=None)
        self.addCleanup(self.connection.close)
        self.connection.executescript("""
          CREATE TABLE projection_projects(project_id,deleted_at,archived_at);
          INSERT INTO projection_projects VALUES('project',NULL,NULL);
          CREATE TABLE orchestration_v2_projection_threads(thread_id,project_id,deleted_at,archived_at);
          INSERT INTO orchestration_v2_projection_threads VALUES('chat','project',NULL,NULL);
          CREATE TABLE orchestration_v2_projection_runs(thread_id,status);
          CREATE TABLE orchestration_v2_projection_runtime_requests(thread_id,status);
          CREATE TABLE orchestration_v2_projection_messages(thread_id,role,payload_json);
        """)
        save(self.folder/'ready.json','{"threadId":"chat","projectId":"project"}')
        save(self.folder/'transcript.txt','Recording, 2 min, 2 speakers\nSpeaker 1, 00:00: 안녕하세요')
        self.delivery = Mock(return_value='chat')

    def run_job(self):
        return process(self.folder,self.database,self.delivery)

    def test_blocks_pending_and_busy(self):
        for table, status in [('runtime_requests','pending'), ('runs','running')]:
            self.connection.execute(f"INSERT INTO orchestration_v2_projection_{table} VALUES('chat',?)",(status,))
            self.assertEqual(self.run_job(),'waiting')
            self.connection.execute(f'DELETE FROM orchestration_v2_projection_{table}')
        self.delivery.assert_not_called()
        self.assertEqual(self.run_job(),'sent')
        self.assertEqual(self.run_job(),'sent')
        self.delivery.assert_called_once_with(['send','chat'],message(self.folder))

    def test_interrupted_delivery(self):
        self.delivery.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.run_job()
        self.assertEqual(self.run_job(),'check-receipt')
        self.connection.execute("INSERT INTO orchestration_v2_projection_messages VALUES('chat','user',?)",
                                (message(self.folder),))
        self.assertEqual(self.run_job(),'sent')
        self.delivery.assert_called_once()

    def test_archived_chat_opens_new_one(self):
        self.connection.execute('DELETE FROM orchestration_v2_projection_threads')
        self.assertEqual(self.run_job(),'sent')
        self.delivery.assert_called_once_with(['start','project'],message(self.folder))

    def test_large_transcript_in_draft(self):
        save(self.folder/'ready.json','{"threadId":null,"projectId":"project"}')
        save(self.folder/'transcript.txt','Recording, 2 hours\n'+'안녕하세요'*24000)
        self.assertEqual(self.run_job(),'sent')
        arguments,text = self.delivery.call_args.args
        self.assertEqual(arguments,['start','project'])
        self.assertIn('transcript.txt',text)
        self.assertLess(len(text),1000)

    def test_local(self):
        self.assertEqual(process(self.folder,None,self.delivery),'local')
        self.delivery.assert_not_called()


    def test_ready_transcript_during_another_recording(self):
        from worker import eligible
        self.assertTrue(eligible(self.folder,(self.folder.parent/'other',None),{}))
        self.assertFalse(eligible(self.folder,(self.folder,None),{}))

    def test_missing_cli_before_send(self):
        self.delivery.side_effect = FileNotFoundError()
        self.assertEqual(self.run_job(),'waiting-for-cli')
        self.assertFalse((self.folder/'sending').exists())
        self.delivery.side_effect = None
        self.assertEqual(self.run_job(),'sent')

    def test_unreadable_cli_state_does_not_claim_send(self):
        from unittest.mock import patch
        with patch("worker.socket.create_connection"), patch("worker.server_cli", side_effect=ValueError()):
            self.assertEqual(process(self.folder, self.database), "waiting-for-cli")
        self.assertFalse((self.folder/"sending").exists())

    def test_partial_never_delivered(self):
        from worker import eligible
        (self.folder/'transcript.txt').rename(self.folder/'partial.txt')
        self.assertFalse(eligible(self.folder,(self.folder.parent/'other',None),{}))
        save(self.folder/'no-speech','audio retained')
        self.assertEqual(self.run_job(),'no-speech')
        self.delivery.assert_not_called()
