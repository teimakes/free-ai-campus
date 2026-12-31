/** 메시지가 없을 때 첫 메시지를 입력하라는 안내를 표시한다. */
import styles from "./styles.module.css";

export function EmptyState() {
  return (
    <div class={styles.emptyState}>
      <p>메시지를 입력하면 대화가 시작됩니다.</p>
    </div>
  );
}
