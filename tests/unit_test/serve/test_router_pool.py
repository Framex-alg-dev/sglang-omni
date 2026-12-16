import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, main

from deploy.staging_router_frontend import ExistingDecisionGPU


@dataclass
class Sampling:
    temperature: float = 0.0


class RouterPoolTest(IsolatedAsyncioTestCase):
    async def test_reuse_transport_without_request_state(self):
        calls = []
        connections = []

        async def receive(reader, writer):
            connections.append(writer)
            try:
                while True:
                    raw = await reader.readuntil(b"\r\n\r\n")
                    size = next(int(h.split(b":")[1]) for h in raw.lower().splitlines()
                                if h.startswith(b"content-length:"))
                    await reader.readexactly(size)
                    calls.append(raw.lower())
                    body = b'{"choices":[{"message":{"content":"0"}}]}'
                    writer.write(
                        b"HTTP/1.1 200 OK\r\nSet-Cookie: turn=private\r\nContent-Length: "
                        + str(len(body)).encode() + b"\r\n\r\n" + body
                    )
                    await writer.drain()
            except asyncio.IncompleteReadError:
                pass
            finally:
                writer.close()
                await writer.wait_closed()

        async with await asyncio.start_server(receive, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            adapter = ExistingDecisionGPU(f"http://127.0.0.1:{port}/", "test")
            req = SimpleNamespace(model="router", sampling=Sampling(), messages=[],
                                  metadata={}, max_tokens=1)
            try:
                for rid in ("first", "second"):
                    result = await adapter.completion(req, request_id=rid)
                    self.assertEqual(result.text, "0")
            finally:
                await adapter.aclose()
            self.assertEqual(len(connections), 1)
            self.assertIn(b"x-request-id: second", calls[1])
            self.assertNotIn(b"cookie:", calls[1])
            self.assertTrue(adapter._client.is_closed)


if __name__ == "__main__":
    main()
