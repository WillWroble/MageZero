"""Terminates the pod this runs in, so a finished pod stops billing at once (the reaper is the fallback).
RunPod sets RUNPOD_POD_ID and a pod-scoped RUNPOD_API_KEY in every pod."""
import json, os, urllib.request

query = 'mutation { podTerminate(input: {podId: "%s"}) }' % os.environ["RUNPOD_POD_ID"]
req = urllib.request.Request("https://api.runpod.io/graphql", data=json.dumps({"query": query}).encode(),
                             headers={"Content-Type": "application/json",
                                      "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}"})
print(urllib.request.urlopen(req, timeout=60).read().decode())
