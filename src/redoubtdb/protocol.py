"""Length-prefixed JSON protocol shared by server and client."""

from __future__ import annotations

import asyncio
import json
import socket
import struct
from typing import Any

from redoubtdb.errors import ProtocolError


PROTOCOL_VERSION = 1
MAX_FRAME_SIZE = 8 * 1024 * 1024
FRAME_HEADER = struct.Struct(">I")


def encode_frame(message: dict[str, Any]) -> bytes:
    try:
        payload = json.dumps(
            message,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ProtocolError("message is not valid JSON data") from error
    if len(payload) > MAX_FRAME_SIZE:
        raise ProtocolError(f"frame exceeds {MAX_FRAME_SIZE} bytes")
    return FRAME_HEADER.pack(len(payload)) + payload


def decode_payload(payload: bytes) -> dict[str, Any]:
    try:
        message = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProtocolError("invalid JSON frame") from error
    if not isinstance(message, dict):
        raise ProtocolError("protocol frame must contain a JSON object")
    return message


def _receive_exact(connection: socket.socket, length: int) -> bytes:
    chunks: list[bytes] = []
    remaining = length
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise EOFError("connection closed during a frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def receive_frame(connection: socket.socket) -> dict[str, Any]:
    header = _receive_exact(connection, FRAME_HEADER.size)
    (length,) = FRAME_HEADER.unpack(header)
    if length == 0 or length > MAX_FRAME_SIZE:
        raise ProtocolError("invalid frame length")
    return decode_payload(_receive_exact(connection, length))


def send_frame(connection: socket.socket, message: dict[str, Any]) -> None:
    connection.sendall(encode_frame(message))


async def receive_frame_async(reader: asyncio.StreamReader) -> dict[str, Any]:
    try:
        header = await reader.readexactly(FRAME_HEADER.size)
    except asyncio.IncompleteReadError as error:
        raise EOFError("connection closed") from error
    (length,) = FRAME_HEADER.unpack(header)
    if length == 0 or length > MAX_FRAME_SIZE:
        raise ProtocolError("invalid frame length")
    try:
        payload = await reader.readexactly(length)
    except asyncio.IncompleteReadError as error:
        raise EOFError("connection closed during a frame") from error
    return decode_payload(payload)


async def send_frame_async(
    writer: asyncio.StreamWriter,
    message: dict[str, Any],
) -> None:
    writer.write(encode_frame(message))
    await writer.drain()
