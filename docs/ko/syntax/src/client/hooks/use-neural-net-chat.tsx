/**
 * XOR 학습 명령 `single-layer [epochs]` 또는 `multi-layer [epochs]`를 받아 에포크별 손실을 표시한다.
 * 마지막에는 입력별 예측과 학습 성공 여부를 표시한다.
 */
import type { EpochData, NeuralNetSummary } from "../components/neural-net-result/index.js";

import { NeuralNetResult } from "../components/neural-net-result/index.js";
import { useSSEChat } from "./use-sse-chat.js";

const WHITESPACE = /\s+/;

type NeuralNetEvent = EpochData | NeuralNetSummary;

export function useNeuralNetChat() {
  return useSSEChat<{ epochs: EpochData[] }, NeuralNetEvent>({
    endpoint: "/neural-net",
    title: "신경망",
    tagline: "단층 또는 다층 신경망으로 XOR를 학습한다.",
    buildBody: (input) => {
      const parts = input.trim().split(WHITESPACE);
      const mode = parts[0] === "multi-layer" ? "multi-layer" : "single-layer";
      const epochs = parts[1] ? Number.parseInt(parts[1], 10) || 5000 : 5000;
      return { mode, epochs };
    },
    initState: () => ({ epochs: [] }),
    onEvent: (parsed, state) => {
      if ("epoch" in parsed) {
        state.epochs.push(parsed as EpochData);
        return <NeuralNetResult epochs={[...state.epochs]} />;
      }
      if ("predictions" in parsed) {
        return <NeuralNetResult epochs={[...state.epochs]} summary={parsed as NeuralNetSummary} />;
      }
    },
  });
}
