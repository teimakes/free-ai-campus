/** 실습 선택 메뉴와 선택한 화면의 제목 및 설명을 표시한다. */
import type { RoutePath } from "@w3cj/ruta";
import { Link, useLocation } from "@w3cj/ruta";
import { useChatContext } from "../../hooks/use-chat-context.js";
import styles from "./styles.module.css";

const options: { path: RoutePath; label: string }[] = [
  { path: "/", label: "규칙 기반 대화" },
  { path: "/neural-net-xor", label: "XOR 신경망" },
  { path: "/bpe-token", label: "BPE 토크나이저" },
  { path: "/train-embed", label: "단어 임베딩 훈련" },
  { path: "/train-transformer", label: "Transformer 훈련" },
];

export function Header() {
  const { title, tagline } = useChatContext();
  const { location } = useLocation();

  return (
    <div class={styles.header}>
      <select aria-label="실습 선택" class={styles.select}>
        {options.map(route => (
          <Link
            key={route.path}
            to={route.path}
            asChild
          >
            <option selected={location === route.path} value={route.path}>{route.label}</option>
          </Link>
        ))}
      </select>
      <h1 class={styles.title}>{title}</h1>
      <p class={styles.tagline}>{tagline}</p>
    </div>
  );
}
