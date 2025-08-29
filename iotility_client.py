import os, requests

class IoTilityClient:
    def __init__(self):
        self.url = os.getenv("IOTILITY_URL","http://mock.iotility/api")
        self.key = os.getenv("IOTILITY_KEY","demo-key")

    def send_telemetry(self, payload: dict):
        try:
            r = requests.post(f"{self.url}/telemetry", json=payload, headers={"Authorization":f"Bearer {self.key}"})
            return r.json()
        except Exception as e:
            return {"status":"mocked","error":str(e)}

    def send_remediation(self, action: dict):
        try:
            r = requests.post(f"{self.url}/remediate", json=action, headers={"Authorization":f"Bearer {self.key}"})
            return r.json()
        except Exception as e:
            return {"status":"mocked","error":str(e)}
