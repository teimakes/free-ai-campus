/** Transformer의 모델 설정, 에포크별 손실, 학습 중에 생성한 문장과 최종 결과를 표시한다. */
import styles from "./styles.module.css";

export type InitData = {
  vocabSize: number;
  contextLen: number;
  embeddingDim: number;
  numHeads: number;
  ffDim: number;
  numLayers: number;
  totalParams: number;
  temperature: number;
  topP: number;
  corpusSentences: number;
  trainingSequences: number;
};

export type EpochData = {
  epoch: number;
  loss: number;
  sample?: string;
};

export type Sample = {
  epoch: number;
  text: string;
};

export type TransformerSummary = {
  architecture: string;
  finalLoss: number;
};

type Props = {
  init?: InitData;
  epochs: EpochData[];
  samples: Sample[];
  summary?: TransformerSummary;
};

function lossClass(loss: number) {
  if (loss < 2.0)
    return styles.lossLow;
  if (loss > 4.0)
    return styles.lossHigh;
  return "";
}

export function TrainTransformerResult({ init, epochs, samples, summary }: Props) {
  return (
    <div class="vstack">
      {init && (
        <>
          <div class={styles.label}>모델 구조</div>
          <div class={styles.config}>
            <div class={styles.configItem}>
              어휘 수
              {" "}
              <span class={styles.configValue}>{init.vocabSize}</span>
            </div>
            <div class={styles.configItem}>
              임베딩 차원
              {" "}
              <span class={styles.configValue}>{init.embeddingDim}</span>
            </div>
            <div class={styles.configItem}>
              층 수
              {" "}
              <span class={styles.configValue}>{init.numLayers}</span>
            </div>
            <div class={styles.configItem}>
              헤드 수
              {" "}
              <span class={styles.configValue}>{init.numHeads}</span>
            </div>
            <div class={styles.configItem}>
              피드포워드 은닉 차원
              {" "}
              <span class={styles.configValue}>{init.ffDim}</span>
            </div>
            <div class={styles.configItem}>
              문맥 길이
              {" "}
              <span class={styles.configValue}>{init.contextLen}</span>
            </div>
            <div class={styles.configItem}>
              매개변수 수
              {" "}
              <span class={styles.configValue}>{init.totalParams.toLocaleString()}</span>
            </div>
            <div class={styles.configItem}>
              온도
              {" "}
              <span class={styles.configValue}>{init.temperature}</span>
            </div>
            <div class={styles.configItem}>
              top-p
              {" "}
              <span class={styles.configValue}>{init.topP}</span>
            </div>
            <div class={styles.configItem}>
              학습 시퀀스 수
              {" "}
              <span class={styles.configValue}>{init.trainingSequences}</span>
            </div>
          </div>
        </>
      )}

      {epochs.length > 0 && (
        <>
          <div class={styles.label}>{summary ? "훈련" : "훈련 중…"}</div>
          <div class={styles.epochList}>
            {epochs.map((e, i) => (
              <div key={i} class={styles.epochRow}>
                <span class={styles.epochNum}>
                  에포크
                  {" "}
                  {e.epoch}
                </span>
                <span class={lossClass(e.loss)}>
                  손실
                  {" "}
                  {e.loss.toFixed(6)}
                </span>
              </div>
            ))}
          </div>
        </>
      )}

      {samples.length > 0 && (
        <>
          <div class={styles.label}>생성한 텍스트</div>
          <div class={styles.samples}>
            {samples.map((s, i) => (
              <div key={i} class={styles.sample}>
                <div class={styles.sampleEpoch}>
                  에포크
                  {" "}
                  {s.epoch}
                </div>
                <div class={styles.sampleText}>{s.text}</div>
              </div>
            ))}
          </div>
        </>
      )}

      {summary && (
        <div class={styles.verdict}>
          {summary.architecture}
          {" "}
          최종 손실
          {" "}
          {summary.finalLoss.toFixed(4)}
        </div>
      )}
    </div>
  );
}
