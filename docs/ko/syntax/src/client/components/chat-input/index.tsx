/** 메시지 입력창과 전송 버튼이다. Enter는 메시지를 전송하고 Shift+Enter는 줄을 바꾼다. */
import { useEffect, useRef } from "hono/jsx";

import { useChatContext } from "../../hooks/use-chat-context.js";
import styles from "./styles.module.css";

type ChatInputProps = {
  onSend: () => void;
};

export function ChatInput({ onSend }: ChatInputProps) {
  const { input, loading, setInput } = useChatContext();
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  return (
    <div class={styles.wrapper}>
      <textarea
        ref={inputRef}
        rows={4}
        value={input}
        onInput={event => setInput((event.target as HTMLTextAreaElement).value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            onSend();
          }
        }}
        placeholder="메시지를 입력하세요"
      />
      <button
        onClick={onSend}
        disabled={loading}
        data-variant="primary"
      >
        보내기
      </button>
    </div>
  );
}
