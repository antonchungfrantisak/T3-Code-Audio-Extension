from contextlib import closing
from http.client import HTTPConnection
import json
from unittest.mock import patch
import unittest
import test_status
from worker import eligible, save, start_live


class Removal(unittest.TestCase):
    setUp = test_status.Status.setUp
    post = test_status.Status.post
    finished = test_status.Status.finished

    def discard(self, mode="discard"):
        return self.post("discard", {"mode": mode})

    def test_discard_prevents_delayed_upload_or_finish(self):
        self.assertEqual(self.post("discard", {"mode":"discard"}, token="bad")[0], 401)
        self.assertEqual(self.post("discard", {"mode":"discard"}, origin="https://bad.example")[0], 403)
        self.assertEqual(self.discard("invalid")[0], 400)
        self.assertEqual(self.discard(), (200, {"state":"removed"}))
        self.assertEqual(self.discard(), (200, {"state":"removed"}))
        self.assertEqual(self.post("finish", {"count":1,"threadId":"chat","projectId":"project"})[0],409)
        with closing(HTTPConnection("127.0.0.1",self.server.server_address[1])) as connection:
            connection.request("PUT", f"/recordings/{self.identifier}/0",body=bytes(16),
                headers={"Authorization":"Bearer synthetic-token","Origin":"app://t3-code"})
            response = connection.getresponse()
            response.read()
            self.assertEqual(response.status,409)
        self.assertFalse((self.folder/"ready.json").exists())
        self.assertFalse(eligible(self.folder,None,{}))

    def test_active_and_recycle_failure(self):
        (self.folder/"chunks").mkdir(parents=True)
        save(self.folder/"chunks/0.f32","test")
        save(self.folder/"status","transcribing")
        self.assertEqual(self.discard(),(202,{"state":"removing"}))
        self.assertIsNone(start_live(self.folder.parent,set()))
        save(self.folder/"status","waiting-for-complete-audio")
        with patch("recording_removal.recycle_recording_files",side_effect=OSError()):
            self.assertEqual(self.discard()[0],503)
        self.assertTrue((self.folder/"chunks/0.f32").exists())
        with patch("recording_removal.recycle_recording_files") as recycle:
            self.assertEqual(self.discard()[0],200)
            recycle.assert_called_once_with(self.folder)

    def test_protect_chat_and_shared_files(self):
        self.finished()
        self.assertEqual(self.discard()[0],409)
        self.assertEqual(self.discard("remove")[0],409)
        save(self.folder/"sent","chat")
        save(self.folder/"transcript.txt","test transcript")
        save(self.folder/"ready.json",json.dumps({"sharedFile":"test.m4a","count":1}))
        self.assertEqual(self.discard("remove")[0],409)
        save(self.folder/"ready.json",json.dumps({"threadId":"chat","count":1}))
        with patch("recording_removal.recycle_recording_files") as recycle:
            self.assertEqual(self.discard("remove")[0],200)
            self.assertEqual(self.discard("remove")[0],200)
            recycle.assert_called_once_with(self.folder)
        self.assertEqual((self.folder/"transcript.txt").read_text(),"test transcript")
        self.assertEqual(self.post("retry")[1],{"state":"removed"})

