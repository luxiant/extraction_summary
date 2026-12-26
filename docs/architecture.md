# 시스템 아키텍처 정본 (Extractive Summary Architecture)

> **Scope:** 본 문서는 비-ML 다국어 결정론적 추출 요약 파이프라인의 설계 불변식, 단방향 4계층 Rust 워크스페이스 구조, 데이터 계약 및 외부 언어 자원 격리 경계를 기술한다. 세부 코드 관례와 품질 게이트는 `.agents/rules/rust-conventions.md`에 위임한다.
> **Audience:** 메인테이너 및 설계·실행 에이전트 (Internal)

## 1. System Scope and Design Invariants

본 저장소는 `x86_64-unknown-linux-gnu` 단일 타깃에서 동작하는 비-ML 다국어 추출적 요약 및 요약 범위(`SummaryScoped`) 희소 색인 파이프라인을 구현한다. 시스템 전체는 다음 네 가지 핵심 불변식을 강제한다.

1. **기계 학습 가중치 텐서 전면 배제 (Zero ML Weights)**: 사전학습 신경망 모델, 정적·온라인 임베딩, 확률적 토픽 모델, 그리고 CRF나 신경망 파라미터를 내장한 형태소 분석기를 일절 사용하지 않는다. 텍스트 정규화, 문장 분리, 특징 추출, 그래프 점수 산출, 문장 선택, 담화 후처리, 희소 특징 추출은 모두 결정론적 규칙과 이산·선형대수 연산만으로 수행한다.
2. **엄격한 비트-결정론성 (Strict Bit-Determinism)**: 동일한 입력(`ArticleInput`), 동일한 설정(`PipelineConfig`), 동일한 토크나이저 및 닫힌 집합 자원 스냅샷이 주어지면 단일 스레드 호출(`summarize`)과 `rayon` 문서 단위 병렬 호출(`summarize_batch`)은 항상 100% 동일한 정규화 JSON 바이트와 SHA-256 해시를 산출한다. 이를 보장하기 위해 `crates/sum-core` 내부에서 비결정적 해시 컬렉션(`HashMap`, `HashSet`)을 전면 금지하고 `BTreeMap`, `BTreeSet`, 정렬된 `Vec` 및 정렬된 CSR/CSC 희소 행렬만 사용한다.
3. **형식 검증된 순수 정수 선택기 (`spec/StageA3.lean` ↔ `sum_core::stage_a3`)**: 문장 부분집합 목적함수 $F(S)$는 단조성과 수확 체감 서브모듈러성이 Lean 4 표준 라이브러리(`Init`) 위에서 형식 증명된 `spec/StageA3.lean` 명세를 1:1로 이식한다. 목적함수 누적에는 `u64`/`i64` 정수만 사용하고, 한계 이득 대 비용 비교(`cand_better_metrics`)와 조기 중단 판정($\theta_p / \theta_q = 15 / 100$)에는 나눗셈이 없는 `i128` 교차곱과 4단 전순서 동점 규칙을 적용한다.
4. **트랙 간 정보 유출 컴파일 타임 차단 (`ProjectionBarrier`)**: 트랙 A의 원문 전체 표현(`EphemeralDocIR`)은 `ProjectionBarrier::project`가 값 소유권 이동(by-value)으로 소비하여 즉시 폐기한다. 트랙 B(`sum_core::track_b`)는 오직 선택된 요약 문장, 요약 내 실재가 재검증된 스팬(`summary_spans`), 실행 계수기만 보존한 `SummaryProjection` 참조만 입력받으므로 탈락 문장의 어휘나 원문 전체 ISF 통계가 희소 벡터 및 필터 슬롯으로 유출될 수 없다.

명시적 제외 대상은 다음과 같다. 입력 계약(`ArticleInput`)은 `title`, `body`, `lang` 세 필드만 수용하며 발행일 등 외부 관계형 메타데이터 필드를 포함하지 않는다. 또한 워크스페이스 전역에 `#![deny(unsafe_code)]`를 적용하여 `unsafe` 블록을 허용하지 않는다.

## 2. System and Layer Hierarchy

파이프라인의 논리적 3계층(언어 플러그인 프런트엔드 ↔ 정규 개념 및 투영 경계 ↔ 보편 수리·가드 코어)은 저장소 내에서 단방향 4계층 Rust 크레이트 워크스페이스와 Lean 4 형식 명세로 물리적 격리를 이룬다.

```mermaid
flowchart TD
    LeanSpec["spec/StageA3.lean (Lean 4 Formal Specification)"] -. "1:1 Pure-Integer Port" .-> SumCore["crates/sum-core (SA-IS, Features, C2F-FAR Blocks, CSR Laplacian, Chains, Discourse, StageA3, Barrier, TrackB)"]
    SumCore --> SumOracle["crates/sum-oracle (HfTokenCostOracle, WhitespaceMockOracle)"]
    SumCore --> SumLang["crates/sum-lang (Iso639Router, ClosedClassToml Re-export, Type0FallbackPlugin)"]
    SumCore --> SumPy["crates/sum-py (Phase1Pipeline, PyO3 NewsSummarizer, rayon Batch)"]
    SumOracle --> SumPy
    SumLang --> SumPy
```

각 구성 요소의 책임과 허용 의존성 경계는 아래 표와 같다.

| 구성 요소 | 경로 | 책임 범위 | 직접 의존 크레이트 |
|---|---|---|---|
| 형식 명세 | `spec/StageA3.lean` | `StageA3` 목적함수 단조성·서브모듈러성, 원자적 의존 폐포 닫힘, `candBetter` 엄격 전순서, `i64`/`i128` 오버플로 부재, 예산 준수 및 종료성 증명 | Lean 4 `Init` |
| 보편 수리·담화 코어 | `crates/sum-core` | `PipelineConfig`, 입출력 계약, `O(L)` SA-IS + Kasai LCP 극대 반복 구문(`sais`), 3종 특징(`features`), 하이브리드 C2F-FAR 블록 분할(`blocks`), 3-Layer 정렬 CSR 및 `sprs-ldl` 볼록 라플라시안(`graph`), 정적 `WM = 6` 사슬(`chains`), 담화 폐포·트리밍(`discourse`), `stage_a3`, `ProjectionBarrier`, `sha256-be31-v1`(`hash`), `track_b` | `serde`, `toml`, `sha2`, `unicode-normalization`, `unicode-segmentation`, `sprs`, `sprs-ldl` (개발: `proptest`) |
| 토큰 비용 오라클 | `crates/sum-oracle` | Hugging Face `tokenizer.json` 바이트 해시 계측 및 토큰 수 산출(`HfTokenCostOracle`), 오프라인 결정론적 테스트 오라클(`WhitespaceMockOracle`) | `sum-core`, `tokenizers`, `sha2` |
| 언어 프런트엔드 | `crates/sum-lang` | ISO 639-3 결정론적 라우터(`Iso639Router`), 닫힌 집합 TOML 로더(`ClosedClassToml`), Unicode NFC 및 확장 문장 경계(`।`, `॥`, `؟`) 분리 플러그인(`Type0FallbackPlugin`) | `sum-core`, `unicode-normalization`, `unicode-segmentation`, `serde`, `toml`, `sha2` |
| 파이프라인 및 Python 바인딩 | `crates/sum-py` | End-to-End 실행기(`Phase1Pipeline`), 브리지 정제 규약(D-19), PyO3 확장 모듈(`extraction_summary`), GIL 해제(`py.detach`), `rayon` 문서 단위 병렬 배치 | `sum-core`, `sum-oracle`, `sum-lang`, `pyo3`, `rayon`, `serde_json` |

## 3. Core Data Model, Pipeline Flow, and Error Model

단일 문서 요약 실행(`Phase1Pipeline::summarize`)은 다음 순서로 데이터를 변환한다.

1. **정규화 및 언어 라우팅**: 입력 제목과 본문의 앞뒤 공백을 제거한 뒤 Unicode NFC로 정규화한다. `Iso639Router::route`는 `lang` 문자열을 ASCII 소문자로 정규화하여 `Type1Inflected`(`eng`, `spa`, `fra`, `deu`, `rus`), `Type2CjkLattice`(`jpn`, `cmn`, `yue`), `Type3ArabicClitic`(`ara`), `Type4DevanagariAbugida`(`hin`), 또는 `Type0Fallback`(`fallback-zero-res`)으로 결정론적 라우팅을 수행한다.
2. **토큰 비용 계측 및 이중 예산 조기 차단**: `TokenCostOracle::count_raw`로 본문 총 토큰 수를 계측한다. 본문 토큰 수가 `min_body_tokens`(기본값 `200`) 미만이면 문단 분할이나 그래프 연산에 진입하기 전에 즉시 `GateVerdict::Reject`(`GateReason::InputTooShort`)를 반환한다. 제목이 `b_title_cap`(기본값 `96`)을 초과하면 문자 경계 이진 탐색으로 절단하고 `TitleTruncated` 플래그를 기록하며, 절대 상한과 상대 예산의 최솟값으로 유효 예산 `B_eff`를 산출한다.
3. **문단·문장 분리 및 브리지 정제 (D-19)**: `split_explicit_paragraphs`가 빈 줄(`\n\n`, `\r\n\r\n`) 경계로 명시적 문단을 나눈 뒤 `LanguagePlugin::segment_sentences`가 문장을 분리한다. 토큰 비용이 `0`인 퇴화 조각은 즉시 제거하고, 최대 `N_MAX = 4096`문장 상한과 단일 문장 `cost > 512` 부적격 가드를 적용해 `StageA3Input`의 `ValidInput` 전제를 항시 충족시킨다.
4. **언어 중립 3종 특징 추출 및 SA-IS 극대 반복 구문 (`sais`, `features`)**: 문장·구절 고유 센티널(`>= 0x110000`)로 경계를 격리한 시퀀스에서 4-패스 기수 정렬 알파벳 압축, `O(L)` SA-IS 접미사 배열, `O(L)` Kasai LCP, 단조 구간 스택 스캔을 통해 좌·우 극대 반복 구문(`MR`)을 추출한다. 여기에 UAX #29 단어 및 무공백 스크립트 문자 `2..=3`-gram(`LEX`)과 수치·통화(`Quantity`), 절대 시점(`ExplicitDate`), 독일어(`deu`) 단일 명사 대문자화 가드를 포함한 개체 앵커(`EntityAnchor`) 패턴 팩트(`FACT`)를 결합하여 최대 `F_FACT_MAX = 2048`개의 Stage A3 `Fact` 목록을 조립한다.
5. **하이브리드 담화 블록 분할 (`blocks`)**: 명시적 문단이 2개 이상이면 문단 경계를 보존하고, 단일 거대 문단(`N >= 6`) 기사에 한해 좌우 윈도우($w = 2$) 코사인 유사도 골짜기 깊이를 계산하는 C2F-FAR 극소점 분할(임계치 $\mu_d + 0.5\sigma_d$, 최소 블록 크기 2문장)을 수행한 뒤 `BLOCKS_MAX = 256` 상한으로 인접 병합한다.
6. **3-Layer 정렬 CSR 그래프 및 볼록 라플라시안 닫힌 해 (`graph`)**: 문장 `[0..N)`, 특징 `[N..N+M)`, 블록 `[N+M..N+M+B)` 노드에 대해 정확 역색인 $\tau \cdot \text{BM25+} \cdot \text{ISF}$ 가중치, 온톨로지 슬롯(`ontology_edges`), 블록 결합(`gamma_blk`) 대칭 엣지를 `(row, col)` 정렬 희소 행렬로 조립한다. 중심성·제목 재현율(제목 부재 시 `(0.64, 0.0, 0.36)` 재정규화)·리드 감쇠로 사전 벡터 $\mathbf{y}$를 구성하고, 리프(블록·특징) 선소거 결정론적 순열을 적용한 `sprs_ldl::LdlNumeric`으로 대칭 양의 정부호 계 $(\mathbf{I} + \lambda\mathbf{L})\mathbf{x}^* = \mathbf{y}$를 풀어 `0..=1_000_000`(`S_SCALE`) 정수로 정량화한다.
7. **어휘 사슬, 담화 폐포 연결 및 `StageA3` 선택 (`chains`, `discourse`, `stage_a3`)**: 출현 간격 `<= 6`(`WM = 6`)인 정적 어휘 사슬(최대 `CHAINS_MAX = 2048`)과 `ClosedClassToml` 기반 선행 문장 `parent[i] = Some(i - 1)` 의존 링크를 구축한 뒤 `stage_a3_run`으로 최적 문장 집합 $S^*$를 선택한다. 선택 직후 선행 문장이 제외된 고립 접속부사(`trimmable_connectives`)를 제거하고, `TokenCostOracle::count_assembled <= 512` 불변식을 검증하여 초과 시 폐포 닫힘을 보존하는 최저 점수 리프 문장만 결정론적으로 탈락시킨다.
8. **소유권 장벽 통과 및 `SummaryProjection` 전용 Track B (`barrier`, `track_b`)**: `ProjectionBarrier::project`가 `EphemeralDocIR`을 소비·폐기하고 요약 내부에서 재검증된 `MR` 스팬만 `SummaryProjection`으로 넘긴다. `evaluate_track_b`는 `BaseType * ZoneBoost * g_tf` 가중치를 최대값 기준 정수 `ppm`(`1_000_000`)으로 정규화해 상위 `k_max = 64`개의 `sparse_terms` 및 `sha256-be31-v1` 오름차순 `sparse_vector`를 생성하고, 사전순 정렬 `filter_slots`, 정수 중복도(`summary_nid_ppm`), 압축률(`compression_ratio_ppm`), 그리고 최종 품질 게이트(`PASS`, `PASS_WITH_FLAG`, `REJECT`)를 판정한다.

배치 처리(`summarize_batch`)에서는 GIL을 해제한 상태로 `rayon`이 문서 단위로만 병렬 실행을 수행하고 입력 순서를 그대로 보존한다. 모든 설정·토크나이저·닫힌 집합·행렬 분해·배치 입력 검증 오류는 조용한 실패 없이 명시적 타입 에러로 즉시 반환된다.

## 4. External Dependencies, Language Resources, and Isolation Boundaries

루트 `Cargo.toml`의 `[workspace.dependencies]`에 승인된 외부 크레이트 전량과 연결 상태는 다음과 같다.

| 크레이트 | 버전 제약 | 피처 구성 | 연결 크레이트 및 격리 상태 |
|---|---|---|---|
| `unicode-normalization` | `0.1.26` | 기본 피처 | `sum-core`, `sum-lang` (Unicode NFC 정규화) |
| `unicode-segmentation` | `1.14.0` | 기본 피처 | `sum-core`, `sum-lang` (UAX #29 문장 및 어휘 경계 분리) |
| `sha2` | `0.10.9` | 기본 피처 | `sum-core`, `sum-oracle`, `sum-lang` (SHA-256 매니페스트 및 `sha256-be31-v1` 해시) |
| `serde` | `1.0` (`derive`) | `derive` | `sum-core`, `sum-lang` (설정 및 입출력 직렬화) |
| `serde_json` | `1.0` | 기본 피처 | `sum-py` (정규화 JSON 직렬화 및 비트-동일성 검증) |
| `toml` | `1.0` | 기본 피처 | `sum-core`, `sum-lang` (`PipelineConfig` 및 `ClosedClassToml` 파싱) |
| `sprs` | `0.11.6` | `default-features = false` (`sprs-ldl` 연동) | `sum-core` (`graph.rs` 3-Layer 정렬 희소 행렬 구축) |
| `sprs-ldl` | `0.10.0` | 기본 순수 Rust 피처 (SuiteSparse C 미사용) | `sum-core` (`graph.rs` 단일 스레드 결정론적 희소 $\text{LDL}^\top$ 분해) |
| `tokenizers` | `0.23.2` | `default-features = false`, `features = ["fancy-regex"]` | `sum-oracle` 단독 격리 (C `onig` 및 C++ `esaxx_fast` 배제) |
| `pyo3` | `0.30.1` | `macros` (`maturin` 빌드 시 `sum-py/extension-module` 활성화) | `sum-py` 단독 격리 |
| `rayon` | `1.12.0` | 기본 피처 | `sum-py` 단독 격리 (문서 단위 배치 병렬화 전용) |
| `proptest` | `1.12.0` | 기본 피처 (`dev-dependencies`) | `sum-core` (`sais` 및 `stage_a3` 속성 기반 동치·공리 테스트 전용) |
| `fst`, `daachorse` | `0.4.7`, `3.0.3` | 기본 피처 | 워크스페이스 화이트리스트 등재 완료 (기계적 형태소 사전 착지 전까지 멤버 미연결) |

외부 설정과 언어 자원은 모두 `audit.resource_manifest`(`BTreeMap<String, String>`)에 SHA-256 16진수 다이제스트로 고정된다(`pipeline_config_sha256`, `tokenizer_artifact_sha256`, `closed_class_toml_sha256`, `sparse_hash_spec`, `routed_plugin_id`). 기본 설정 및 닫힌 집합 샘플은 `resources/default_pipeline.toml`, `resources/closed_class_sample.toml`, `resources/closed_class/deu.toml`에 위치한다.

## 5. Known Limitations and Deferred Scope

현재 코드베이스에 착지된 범위와 후속 구현으로 이관된 경계는 다음과 같다.

- **언어별 기계적 형태소 분석기**: `Iso639Router`가 등록된 언어 코드를 각 형태소 패밀리(`Type1Inflected`~`Type4DevanagariAbugida`)로 분기하고 `features.rs`가 언어 중립 UAX #29 어휘·스크립트 적응형 문자 `2..=3`-gram·SA-IS 극대 반복 구문·패턴 `FACT`를 추출하지만, `fst` 및 `daachorse` 실사전 기반 굴절어 표제어 복원·아랍어 접어 분리·독일어 합성어 분해 본체는 후속 단계로 이관되어 있다.
- **개념 정규화 (`CILI`) 및 온톨로지 엣지 주입**: `graph.rs`의 `ontology_edges` 매개변수와 `TrackBOutput.concept_ids` 및 `"cili:"` 희소 해시 도메인 슬롯이 배선되어 있으나, OMW v2/Cygnet 오프라인 인덱스 및 단의어 앵커 기반 결정론적 WSD 본체 연동 전까지는 빈 슬라이스(`&[]`, `[]`)로 동작한다.
