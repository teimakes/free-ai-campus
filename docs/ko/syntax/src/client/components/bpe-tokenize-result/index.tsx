/** BPE의 학습 텍스트, 초기 문자, 병합한 기호 쌍과 빈도, 학습한 어휘, 토큰화 결과와 압축률을 표시한다. 각 항목은 접거나 펼칠 수 있다. */
import styles from "./styles.module.css";

export type BpeInit = {
  corpus: string;
  characters: string[];
  charCount: number;
  wordCount: number;
};

export type MergeStep = {
  step: number;
  pair: [string, string];
  frequency: number;
  newToken: string;
  vocabSize: number;
  tokenCount: number;
};

export type BpeResult = {
  inputTokens: string[];
  tokenCount: number;
  originalCharCount: number;
  compressionRatio: string;
};

function displayToken(t: string): string {
  return t.replaceAll(" ", "\u2423").replaceAll("\n", "\\n").replaceAll("\t", "\\t");
}

export function BpeTokenizeResult({
  init,
  mergeSteps,
  result,
}: {
  init?: BpeInit;
  mergeSteps: MergeStep[];
  result?: BpeResult;
}) {
  return (
    <div class="vstack">
      {init && (
        <>
          <details open class={styles.section}>
            <summary class={styles.label}>
              사전 토큰화 결과 (서로 다른 단어
              {init.wordCount}
              {" "}
              개)
            </summary>
            <pre class={styles.corpus}>{init.corpus}</pre>
          </details>

          <details open class={styles.section}>
            <summary class={styles.label}>
              문자 (
              {init.charCount}
              )
            </summary>
            <div class={styles.tokens}>
              {init.characters.map((ch, i) => (
                <span key={i} class={`badge outline ${styles.charBadge}`}>
                  {displayToken(ch)}
                </span>
              ))}
              {init.charCount > init.characters.length && (
                <span class={styles.truncated}>
                  +
                  {init.charCount - init.characters.length}
                  {" "}
                  개 더 있음
                </span>
              )}
            </div>
          </details>
        </>
      )}

      {mergeSteps.length > 0 && (
        <details open class={styles.section}>
          <summary class={styles.label}>
            병합 단계 (
            {mergeSteps.length}
            )
          </summary>
          <div class={styles.mergeList}>
            {mergeSteps.map((m, i) => (
              <div key={i} class={styles.mergeRow}>
                <span class={styles.stepNum}>
                  {m.step}
                  .
                </span>
                <span class={styles.pair}>
                  <span class={styles.pairToken}>{displayToken(m.pair[0])}</span>
                  {" + "}
                  <span class={styles.pairToken}>{displayToken(m.pair[1])}</span>
                </span>
                <span class={styles.arrow}>{"\u2192"}</span>
                <span class={styles.merged}>{displayToken(m.newToken)}</span>
                <span class={styles.freq}>
                  {"\u00D7"}
                  {m.frequency}
                </span>
                <span class={styles.stats}>
                  어휘 수
                  {m.vocabSize}
                  {" "}
                  | 토큰 수
                  {m.tokenCount}
                </span>
              </div>
            ))}
          </div>
        </details>
      )}

      {result && (
        <>
          <details open class={styles.section}>
            <summary class={styles.label}>
              어휘 (서로 다른 토큰
              {new Set(result.inputTokens).size}
              {" "}
              개)
            </summary>
            <div class={styles.tokens}>
              {[...new Set(result.inputTokens)].map(t => (
                <span key={t} class={`badge outline ${styles.vocabBadge}`}>
                  {displayToken(t)}
                </span>
              ))}
            </div>
          </details>

          <details open class={styles.section}>
            <summary class={styles.label}>입력 문장의 토큰화 결과</summary>
            <div class={styles.tokens}>
              {result.inputTokens.map((t, i) => (
                <span key={i} class={`badge outline ${styles.resultBadge}`}>
                  {displayToken(t)}
                </span>
              ))}
            </div>
          </details>

          <div class={styles.compression}>
            {result.originalCharCount}
            {" "}
            문자
            {"\u2192"}
            {" "}
            {result.tokenCount}
            {" "}
            토큰 (압축률
            {result.compressionRatio}
            {" "}
            )
          </div>
        </>
      )}
    </div>
  );
}
