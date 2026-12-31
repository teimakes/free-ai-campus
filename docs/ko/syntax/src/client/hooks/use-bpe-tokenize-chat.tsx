/** BPE가 어휘를 구성하면서 보내는 병합 단계를 순서대로 받아 화면에 표시한다. */
import type { BpeInit, BpeResult, MergeStep } from "../components/bpe-tokenize-result/index.js";

import { BpeTokenizeResult } from "../components/bpe-tokenize-result/index.js";
import { useSSEChat } from "./use-sse-chat.js";

type BpeEvent = BpeInit | MergeStep | BpeResult;

export function useBpeTokenizeChat() {
  return useSSEChat<{ init?: BpeInit; mergeSteps: MergeStep[]; result?: BpeResult }, BpeEvent>({
    endpoint: "/bpe-tokenize",
    title: "BPE 토크나이저",
    tagline: "기호 쌍을 합칠 때마다 BPE 어휘가 어떻게 바뀌는지 확인한다.",
    initState: () => ({ mergeSteps: [] }),
    onEvent: (parsed, state) => {
      if ("corpus" in parsed) {
        state.init = parsed as BpeInit;
        return <BpeTokenizeResult init={state.init} mergeSteps={state.mergeSteps} />;
      }
      if ("pair" in parsed) {
        state.mergeSteps.push(parsed as MergeStep);
        return <BpeTokenizeResult init={state.init} mergeSteps={[...state.mergeSteps]} />;
      }
      if ("inputTokens" in parsed) {
        state.result = parsed as BpeResult;
        return <BpeTokenizeResult init={state.init} mergeSteps={[...state.mergeSteps]} result={state.result} />;
      }
    },
  });
}
