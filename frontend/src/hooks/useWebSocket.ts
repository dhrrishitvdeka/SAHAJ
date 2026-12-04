import { useEffect, useRef, useState } from "react";

type Connection = "connecting" | "online" | "offline";

export function useWebSocket<T>(path: string, receive?: (value: T) => void) {
  const [data, setData] = useState<T | null>(null);
  const [connection, setConnection] = useState<Connection>("connecting");
  const callback = useRef(receive);
  callback.current = receive;

  useEffect(() => {
    let socket: WebSocket | undefined;
    let retry: number | undefined;
    let disposed = false;
    let attempts = 0;

    const connect = () => {
      const url = new URL(path, window.location.href);
      url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
      socket = new WebSocket(url);
      socket.onopen = () => {
        attempts = 0;
        setConnection("online");
      };
      socket.onmessage = (event) => {
        let value: T;
        try {
          value = JSON.parse(event.data) as T;
        } catch {
          return;
        }
        setData(value);
        callback.current?.(value);
      };
      socket.onerror = () => socket?.close();
      socket.onclose = () => {
        if (disposed) return;
        setData(null);
        setConnection("offline");
        retry = window.setTimeout(
          connect,
          Math.min(500 * 2 ** attempts++, 5000),
        );
      };
    };

    setConnection("connecting");
    setData(null);
    connect();
    return () => {
      disposed = true;
      window.clearTimeout(retry);
      if (socket) {
        socket.onopen =
          socket.onmessage =
          socket.onerror =
          socket.onclose =
            null;
        socket.close();
      }
    };
  }, [path]);

  return { data, connection };
}
