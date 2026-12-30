# 시스템 아키텍처 정본 (Extractive Summary Architecture)

> **Scope:** 본 문서는 비-ML 다국어 결정론적 추출 요약 파이프라인의 1차 마일스톤(Phase 0–3, 2026-12-30 최종 승인 종결) 기준선 설계 불변식, 단방향 4계층 Rust 워크스페이스 구조, 데이터 계약 및 외부 언어 자원 격리 경계를 기술한다. 세부 코드 관례와 품질 게이트는 `.agents/rules/rust-conventions.md`에 위임한다.
> **Audience:** 메인테이너 및 설계·실행 에이전트 (Internal)

## 1. System Scope and Design Invariants

본 저장소는 `x86_64-unknown-linux-gnu` 단일 타깃(최소 컴파일러 `rust-version = "1.95"`, `edition = "2021"`)에서 동작하는 비-ML 다국어 추출적 요약 및 요약 범위(`SummaryScoped`) 희소 색인 파이프라인을 구현한다. 시스템 전체는 다음 네 가지 핵심 불변식을 강제한다.

1. **기계 학습 가중치 텐서 전면 배제 (Zero ML Weights)**: 사전학습 신경망 모델, 정적·온라인 임베딩, 확률적 토픽 모델, 그리고 CRF나 신경망 파라미터를 내장한 형태소 분석기를 일절 사용하지 않는다. 텍스트 정규화, 문장 분리, 60개 언어 형태소 분절, 정적 개념 정규화 및 1~2 hop 어의 중의성 해소(WSD), 특징 추출, 그래프 점수 산출, 문장 선택, 담화 후처리, 희소 특징 추출은 모두 결정론적 규칙과 이산·선형대수 연산만으로 수행한다.
2. **엄격한 비트-결정론성 (Strict Bit-Determinism)**: 동일한 입력(`ArticleInput`), 동일한 설정(`PipelineConfig`), 동일한 토크나이저·형태소 사전·닫힌 집합·개념 인덱스 자원 스냅샷이 주어지면 단일 스레드 호출(`summarize`)과 `rayon` 문서 단위 병렬 호출(`summarize_batch`)은 항상 100% 동일한 정규화 JSON 바이트와 SHA-256 해시를 산출한다. 이를 보장하기 위해 `crates/sum-core` 내부에서 비결정적 해시 컬렉션(`HashMap`, `HashSet`)을 전면 금지하고 `BTreeMap`, `BTreeSet`, 정렬된 `Vec` 및 정렬된 CSR/CSC 희소 행렬만 사용한다.
3. **형식 검증된 순수 정수 선택기 (`spec/StageA3.lean` ↔ `sum_core::stage_a3`)**: 문장 부분집합 목적함수 $F(S)$는 단조성과 수확 체감 서브모듈러성이 Lean 4 표준 라이브러리(`Init`) 위에서 형식 증명된 `spec/StageA3.lean` 명세를 1:1로 이식한다. 목적함수 누적에는 `u64`/`i64` 정수만 사용하고, 한계 이득 대 비용 비교(`cand_better_metrics`)와 조기 중단 판정($\theta_p / \theta_q = 15 / 100$)에는 나눗셈이 없는 `i128` 교차곱과 4단 전순서 동점 규칙을 적용한다.
4. **트랙 간 정보 유출 컴파일 타임 차단 (`ProjectionBarrier`) 및 원문 철자 보존**: 트랙 A의 원문 전체 표현(`EphemeralDocIR`)은 `ProjectionBarrier::project`가 값 소유권 이동(by-value)으로 소비하여 탈락 문장과 원문 전체 ISF 통계, 탈락 문장의 `MorphToken` 및 확정 개념 ID를 즉시 폐기한다. 트랙 A `summary_text`는 아랍어 모음 기호(Tashkeel)와 변이 Alef 등을 포함한 원문 NFC 철자를 바이트 경계 그대로 보존하고, 트랙 B(`sum_core::track_b`)는 `SummaryProjection` 내부의 실질형태소(`MorphRole::Content`), 재검증된 극대 반복 구문(`MR`), 패턴 팩트(`FACT`), 확정 개념(`concept_ids`)만을 바탕으로 정규화 키(`SparseTerm.term`)와 요약문 내 최초 원문 표면 근거(`SparseTerm.matched_surface`)를 함께 방출한다.

명시적 제외 대상은 다음과 같다. 입력 계약(`ArticleInput`)은 `title`, `body`, `lang` 세 필드만 수용하며 발행일 등 외부 관계형 메타데이터 필드를 포함하지 않는다. 광동어(`yue`) 및 번체 중국어 변이는 형태소 분석 라우팅 대상에서 제외되어 `Type0Fallback`으로 처리되며, 워크스페이스 전역에 `#![deny(unsafe_code)]`를 적용하여 `unsafe` 블록을 허용하지 않는다.

## 2. System and Layer Hierarchy

파이프라인의 논리적 3계층(언어 플러그인 프런트엔드 ↔ 정규 형태소·투영 경계 ↔ 보편 수리·가드 코어)은 저장소 내에서 단방향 4계층 Rust 크레이트 워크스페이스와 Lean 4 형식 명세로 물리적 격리를 이룬다.

```mermaid
flowchart TD
    LeanSpec["spec/StageA3.lean (Lean 4 Formal Specification)"] -. "1:1 Pure-Integer Port" .-> SumCore["crates/sum-core (MorphToken, ConceptIndex/Thesaurus, WSD, SA-IS, Features, Blocks, 3-Layer CSR Laplacian, Chains, Discourse, StageA3, Barrier, TrackB)"]
    OfflineCompiler["tools/build_concept_index.py (Cygnet / WN-LMF / IndoWordNet / TOML -> EXSUMCI1)"] -. "Static Binary Artifact" .-> SumCore
    SumCore --> SumOracle["crates/sum-oracle (HfTokenCostOracle, WhitespaceMockOracle)"]
    SumCore --> SumLang["crates/sum-lang (Iso639Router 60-Lang, MorphemeSegAdapter, CrossCheckedLemmatizer, ClosedClassToml, Type0FallbackPlugin)"]
    SumCore --> SumPy["crates/sum-py (Phase1Pipeline, PyO3 NewsSummarizer, rayon Batch)"]
    SumOracle --> SumPy
    SumLang --> SumPy
```

각 구성 요소의 책임과 허용 의존성 경계는 아래 표와 같다.

| 구성 요소 | 경로 | 책임 범위 | 직접 의존 크레이트 |
|---|---|---|---|
| 형식 명세 | `spec/StageA3.lean` | `StageA3` 목적함수 단조성·서브모듈러성, 원자적 의존 폐포 닫힘, `candBetter` 엄격 전순서, `i64`/`i128` 오버플로 부재, 예산 준수 및 종료성 증명 | Lean 4 `Init` |
| 오프라인 개념 컴파일러 | `tools/build_concept_index.py` | Cygnet SQLite, OMW 2.0 WN-LMF XML, IndoWordNet(`pyiwn` 및 `IWN-En` 브리지), 도메인 시소러스 TOML, 내장 미니 JSON을 사전 가지치기·정규화하여 결정론적 정적 바이너리(`EXSUMCI1`)로 컴파일 | Python 3 표준 라이브러리 전용 |
| 보편 수리·담화 코어 | `crates/sum-core` | `PipelineConfig`, 입출력 및 `MorphToken` 계약, 3대역 `ConceptIndex`(`EXSUMCI1`)·런타임 `ThesaurusOverlay`(`concept`), 단의어 앵커 기반 1~2 hop 결정론적 WSD(`wsd`), 형태소/문자 이중 모드 `O(L)` SA-IS + Kasai LCP(`sais`), 형태소·개념 통합 특징(`features`), 하이브리드 C2F-FAR 블록 분할(`blocks`), 3-Layer 온톨로지·문장·블록 정렬 CSR 및 `sprs-ldl` 볼록 라플라시안(`graph`), 정적 `WM = 6` 어휘·개념 사슬(`chains`), 형태소 인지 담화 폐포·트리밍(`discourse`), `stage_a3`, `ProjectionBarrier`, `sha256-be31-v1`(`hash`), `SummaryScoped` `track_b` | `serde`, `toml`, `sha2`, `unicode-normalization`, `unicode-segmentation`, `sprs`, `sprs-ldl` (개발: `proptest`) |
| 토큰 비용 오라클 | `crates/sum-oracle` | Hugging Face `tokenizer.json` 바이트 해시 계측 및 토큰 수 산출(`HfTokenCostOracle`), 오프라인 결정론적 테스트 오라클(`WhitespaceMockOracle`) | `sum-core`, `tokenizers`, `sha2` |
| 언어 프런트엔드 | `crates/sum-lang` | 60개 언어 ISO 639-3/639-1 결정론적 라우터(`Iso639Router`, `LangFamily` `Type0`~`Type6`), `morpheme_segmentation` 어댑터(`morph`), 유럽 5개 언어(`eng`, `spa`, `fra`, `deu`, `rus`) 인덱스 교차 검증 경량 표제어 복원기(`lemma`), 닫힌 집합 TOML 로더(`ClosedClassToml`), Unicode NFC 및 확장 문장 경계(`।`, `॥`, `؟`, `۔`, `᱾`, `꯫`) 분리 플러그인(`Type0FallbackPlugin`) | `sum-core`, `morpheme_segmentation`, `unicode-normalization`, `unicode-segmentation`, `serde`, `toml`, `sha2` |
| 파이프라인 및 Python 바인딩 | `crates/sum-py` | End-to-End 실행기(`Phase1Pipeline`), 브리지 정제 규약(D-19), PyO3 확장 모듈(`extraction_summary`), GIL 해제(`py.detach`), `rayon` 문서 단위 병렬 배치 | `sum-core`, `sum-oracle`, `sum-lang`, `pyo3`, `rayon`, `serde_json` |

## 3. Core Data Model, Pipeline Flow, and Error Model

단일 문서 요약 실행(`Phase1Pipeline::summarize`)은 다음 순서로 데이터를 변환한다.

1. **정규화 및 60개 언어 결정론적 라우팅**: 입력 제목과 본문의 앞뒤 공백을 제거한 뒤 Unicode NFC로 정규화한다. `Iso639Router::route`는 `lang` 문자열을 ASCII 소문자로 정규화하여 `morpheme_segmentation`이 지원하는 60개 언어를 `LangFamily` 6종(`Type1Inflected`, `Type2CjkLattice`, `Type3ArabicClitic`, `Type4DevanagariAbugida`, `Type5Agglutinative`, `Type6UnspacedOther`) 및 정규 카탈로그 식별자(`resolved_plugin = "morpheme-seg:<catalog_code>"`, `routed_plugin_id = "<iso639_3>"`)로 매핑한다(`cmn`/`zho` → `morpheme-seg:zh`, `ara`/`arb` → `morpheme-seg:ar`). 광동어(`yue`)와 미등록 코드는 `Type0Fallback`(`"fallback-zero-res"`)으로 라우팅한다.
2. **토큰 비용 계측 및 이중 예산 조기 차단**: `TokenCostOracle::count_raw`로 본문 총 토큰 수를 계측한다. 본문 토큰 수가 `min_body_tokens`(기본값 `200`) 미만이면 문단 분할이나 형태소 분석·그래프 연산에 진입하기 전에 즉시 `GateVerdict::Reject`(`GateReason::InputTooShort`)를 반환한다. 제목이 `b_title_cap`(기본값 `96`)을 초과하면 문자 경계 이진 탐색으로 절단하고 `TitleTruncated` 플래그를 기록하며, 절대 상한과 상대 예산의 최솟값으로 유효 예산 `B_eff`를 산출한다.
3. **문단·문장 분리, 브리지 정제(D-19) 및 형태소 토큰화**: `split_explicit_paragraphs`가 빈 줄 경계로 문단을 나눈 뒤 `LanguagePlugin::segment_sentences`가 문장을 분리한다. 토큰 비용이 `0`인 퇴화 조각은 즉시 제거하고 최대 `N_MAX = 4096`문장 상한과 단일 문장 `cost > 512` 가드를 적용한다. 지원 60개 언어에 대해서는 `sum-lang`의 형태소 어댑터가 문장별 UTF-8 바이트 오프셋 불변식(`byte_start < byte_end`, `is_char_boundary`)이 검증된 `Vec<MorphToken>`(`MorphRole::{Content, Function, Punctuation, Number}`, 원문 `surface`, 정규화 `canonical_key`)을 생성한다.
4. **형태소 우선 3종 특징 추출 및 SA-IS 극대 반복 구문 (`sais`, `features`)**: `MorphToken` 스트림이 존재하는 문장에서는 `Punctuation`을 제외한 `canonical_key` ID 시퀀스(구절·문장 경계는 `>= 0x110000` 고유 센티널로 격리) 위에서 4-패스 기수 정렬 알파벳 압축, `O(L)` SA-IS 접미사 배열, `O(L)` Kasai LCP, 단조 구간 스택 스캔을 수행해 실질형태소를 포함한 형태소 단위 극대 반복 구문(`MR`)을 추출하고 최초 출현 바이트 스팬으로 표면을 복원한다. 동시에 `MorphRole::Content` 토큰의 `canonical_key`(`LEX`)와 수치·통화(`Quantity`), 절대 시점(`ExplicitDate`), 독일어(`deu`) 단일 명사 대문자화 가드를 포함한 개체 앵커(`EntityAnchor`) 패턴 팩트(`FACT`)를 결합해 최대 `F_FACT_MAX = 2048`개의 Stage A3 `Fact` 목록을 조립한다(`Type0Fallback`은 UAX #29 어휘 및 문자 `2..=3`-gram 경로를 사용한다).
5. **하이브리드 담화 블록 분할 및 3대역 정적 개념 WSD (`blocks`, `lemma`, `concept`, `wsd`)**: 명시적 문단이 2개 이상이면 문단 경계를 보존하고, 단일 거대 문단(`N >= 6`) 기사에 한해 좌우 윈도우($w = 2$) 코사인 유사도 골짜기 깊이를 계산하는 C2F-FAR 극소점 분할(임계치 $\mu_d + 0.5\sigma_d$, 최소 블록 크기 2문장)을 수행한 뒤 `BLOCKS_MAX = 256` 상한으로 인접 병합한다. 정적 개념 인덱스(`ConceptIndex`, 3대역 `u64`: `0..=499_999_999` 표준 CILI, `500_000_000..=999_999_999` IndoWordNet, `1_000_000_000..` 도메인 시소러스 `ThesaurusOverlay`)가 활성화된 경우, 실질형태소의 `canonical_key`(유럽 5개 언어 `eng`, `spa`, `fra`, `deu`, `rus`는 인덱스 존재가 교차 검증된 후보 표제어 포함)로부터 후보 개념 목록을 조회한다. 단의어 토큰(`candidates.len() == 1`)을 1차 앵커로 고정한 뒤, 다의어 토큰(`candidates.len() >= 2`)은 동일 담화 블록 내 앵커를 1차로, 블록 내 2-hop 연결이 없을 때 문서 전체 앵커를 2차로 탐색하여 `(ontology_dist, earliest_anchor_sent_idx, concept_id)` 엄격 전순서로 단일 개념을 확정한다(2-hop 이내 앵커 미연결 시 미확정으로 두어 원래 `LEX`만 유지). 확정된 `CILI` 개념($\tau_{\text{CILI}} = 1.0$)은 특징 카탈로그에 합류해 동의어 표면을 단일 특징 노드로 통합한다.
6. **3-Layer 정렬 CSR 그래프 및 볼록 라플라시안 닫힌 해 (`graph`)**: 문장 `[0..N)`, 특징 `[N..N+M)`, 블록 `[N+M..N+M+B)` 노드에 대해 정확 역색인 $\tau \cdot \text{BM25+} \cdot \text{ISF}$ 가중치, 확정 개념 간 1-hop(`gamma_onto_1 = 0.25`)·2-hop(`gamma_onto_2 = 0.10`) 온톨로지 대칭 엣지(`ontology_edges`), 블록 결합(`gamma_blk = 0.20`) 대칭 엣지를 `(row, col)` 정렬 희소 행렬로 조립한다. 중심성·제목 재현율(제목 부재 시 `(0.64, 0.0, 0.36)` 재정규화)·리드 감쇠로 사전 벡터 $\mathbf{y}$를 구성하고, 리프 선소거 결정론적 순열을 적용한 `sprs_ldl::LdlNumeric`으로 대칭 양의 정부호 계 $(\mathbf{I} + \lambda\mathbf{L})\mathbf{x}^* = \mathbf{y}$를 풀어 `0..=1_000_000`(`S_SCALE`) 정수로 정량화한다.
7. **어휘·개념 사슬, 형태소 인지 담화 폐포 연결 및 `StageA3` 선택 (`chains`, `discourse`, `stage_a3`)**: 고-ISF 어휘·확정 `CILI` 개념·`MR`·`FACT` 중 출현 간격 `<= 6`(`WM = 6`)인 정적 작업기억 사슬(최대 `CHAINS_MAX = 2048`)을 조립하고, 원문 문두 및 선두 `MorphToken`(`surface`/`canonical_key` 및 아랍어 자소 폴딩) 대조를 통해 `anaphoric_starts`·비트리밍 `discourse_connectives`와 `i > 0`에서의 `pro_drop_subject_markers` 부재에 대해 `parent[i] = Some(i - 1)` 의존 링크를 구축한 뒤 `stage_a3_run`으로 최적 문장 집합 $S^*$를 선택한다. 선택 직후 선행 문장이 제외된 고립 접속부사(`trimmable_connectives`)를 반드시 원문 NFC 바이트 경계에서만 제거하여 원문 철자를 100% 보존하고, `TokenCostOracle::count_assembled <= 512` 초과 시 폐포 닫힘을 보존하는 최저 점수 리프 문장만 탈락시킨다.
8. **소유권 장벽 통과 및 `SummaryProjection` 전용 Track B (`barrier`, `track_b`)**: `ProjectionBarrier::project`가 `EphemeralDocIR`을 소비·폐기하고 선택 문장의 `MorphToken`, 선택 범위 내 확정 `concept_ids`, 요약 내부에서 재검증된 `MR` 스팬만 `SummaryProjection`으로 넘긴다. `evaluate_track_b`는 기능어(`MorphRole::Function`)를 배제한 실질형태소·재검증 `MR`·`FACT`에 대해 `BaseType * ZoneBoost * g_tf` 가중치를 정수 `ppm`(`1_000_000`)으로 정규화하여 상위 `k_max = 64`개의 `SparseTerm`(`term`, `matched_surface`, `domain`, `index`, `weight_ppm`) 및 `sha256-be31-v1` 오름차순 `sparse_vector`를 산출한다. 요약 내부에서 확정된 고유 개념 ID는 오름차순 `track_b.concept_ids`로 방출되며, `include_cili_in_sparse_vector == true`일 때 `"cili:<decimal>"` 도메인 해시로 `sparse_vector`에 `max` 병합된다. 이어서 사전순 정렬 `filter_slots`, 정수 중복도(`summary_nid_ppm`), 압축률(`compression_ratio_ppm`), 품질 게이트(`PASS`, `PASS_WITH_FLAG`, `REJECT`)를 판정한다.

배치 처리(`summarize_batch`)에서는 GIL을 해제한 상태로 `rayon`이 문서 단위로만 병렬 실행을 수행하고 입력 순서를 그대로 보존한다. 모든 설정·토크나이저·닫힌 집합·형태소 어댑터·행렬 분해·배치 입력 검증 오류는 조용한 실패 없이 명시적 타입 에러로 즉시 반환된다.

## 4. External Dependencies, Language Resources, and Isolation Boundaries

루트 `Cargo.toml`의 `[workspace.dependencies]`에 승인된 외부 크레이트 전량과 연결 상태는 다음과 같다.

| 크레이트 | 버전 제약 | 피처 구성 | 연결 크레이트 및 격리 상태 |
|---|---|---|---|
| `unicode-normalization` | `0.1.26` | 기본 피처 | `sum-core`, `sum-lang` (Unicode NFC 정규화) |
| `unicode-segmentation` | `1.14.0` | 기본 피처 | `sum-core`, `sum-lang` (UAX #29 문장 및 폴백 어휘 경계 분리) |
| `sha2` | `0.10.9` | 기본 피처 | `sum-core`, `sum-oracle`, `sum-lang` (SHA-256 매니페스트 및 `sha256-be31-v1` 해시) |
| `serde` | `1.0` (`derive`) | `derive` | `sum-core`, `sum-lang` (설정 및 입출력 직렬화) |
| `serde_json` | `1.0` | 기본 피처 | `sum-py` (정규화 JSON 직렬화 및 비트-동일성 검증) |
| `toml` | `1.0` | 기본 피처 | `sum-core`, `sum-lang` (`PipelineConfig` 및 `ClosedClassToml` 파싱) |
| `sprs` | `0.11.6` | `default-features = false` (`sprs-ldl` 연동) | `sum-core` (`graph.rs` 3-Layer 정렬 희소 행렬 구축) |
| `sprs-ldl` | `0.10.0` | 기본 순수 Rust 피처 (SuiteSparse C 미사용) | `sum-core` (`graph.rs` 단일 스레드 결정론적 희소 $\text{LDL}^\top$ 분해) |
| `tokenizers` | `0.23.2` | `default-features = false`, `features = ["fancy-regex"]` | `sum-oracle` 단독 격리 (C `onig` 및 C++ `esaxx_fast` 배제) |
| `morpheme_segmentation` | `1.1.0` | `default-features = false`, `features = ["all-languages"]` | `sum-lang` 단독 격리 (순수 안전 Rust 60개 언어 분절·어휘 사전 및 `spacy-resf-*` 파이프라인 브리지, `sum-core` 미의존) |
| `pyo3` | `0.30.1` | `macros` (`maturin` 빌드 시 `sum-py/extension-module` 활성화) | `sum-py` 단독 격리 |
| `rayon` | `1.12.0` | 기본 피처 | `sum-py` 단독 격리 (문서 단위 배치 병렬화 전용) |
| `proptest` | `1.12.0` | 기본 피처 (`dev-dependencies`) | `sum-core` (`sais` 및 `stage_a3` 속성 기반 동치·공리 테스트 전용) |
| `fst`, `daachorse` | `0.4.7`, `3.0.3` | 기본 피처 | 워크스페이스 화이트리스트 예비 등재 (멤버 크레이트 미연결) |

외부 설정과 언어 자원은 모두 `audit.resource_manifest`(`BTreeMap<String, String>`)에 결정론적 메타데이터와 SHA-256 16진수 다이제스트로 고정된다(`pipeline_config_sha256`, `tokenizer_artifact_sha256`, `closed_class_toml_sha256`, `morph_dict_sha256`, `omw_db_sha256`, `thesaurus_toml_sha256`, `sparse_hash_spec`, `input_lang`, `routed_plugin_id`, `resolved_plugin`). 기본 파이프라인 설정은 `resources/default_pipeline.toml`에, 핵심 9개 언어 닫힌 집합 규칙은 `resources/closed_class/{eng,cmn,jpn,spa,ara,rus,fra,deu,hin}.toml`(및 샘플 `resources/closed_class_sample.toml`)에, 오프라인 CI 자급자족용 미니 개념 자원 및 시소러스 샘플은 `resources/concepts/{phase3_mini_concepts.json,phase3_thesaurus_sample.toml}`에 위치한다. 대용량 원천 어휘망(Cygnet SQLite, OMW 2.0 WN-LMF, IndoWordNet)과 이를 `tools/build_concept_index.py`로 컴파일한 프로덕션 `concept_index.bin`(`EXSUMCI1` Little-Endian 정적 바이너리)은 저장소 외부 아티팩트로 격리하고 런타임에 순수 안전 Rust 바이트 이진 탐색 로더(`ConceptIndex::from_file`)로만 소비한다.

## 5. Known Limitations and Deferred Scope

1차 마일스톤(Phase 0–3, 2026-12-30 최종 승인 종결) 기준선에 착지된 범위와 후속 마일스톤으로 이관된 경계는 다음과 같다.

- **유럽 굴절어 표제어 복원 및 광동어·번체 변이 경계**: `morpheme_segmentation`의 `ArchetypeA` 규칙 팩을 사용하는 유럽 굴절어 중 핵심 5개 언어(`eng`, `spa`, `fra`, `deu`, `rus`)는 `sum_lang::lemma::resolve_concepts`가 소규모 불규칙표와 접미사 복원 후보를 생성한 뒤 `ConceptIndex::has_lemma` 존재 검증을 통과한 첫 표제어만 채택하며, 그 외 `ArchetypeA` 언어는 직접 표면·`NORM` 조회 경로를 사용한다(`hin`은 `HindiMorphOptions`, `ara`·`jpn`·`kor`·교착어·드라비다어는 내장 형태소 표제어 분석 활성). 또한 광동어(`yue`) 및 번체자 중국어 변이는 `Type0Fallback`으로 라우팅된다.
- **초장문 위상 확장 및 다중 문서 정렬 경계**: 단일 문서 상한(`N_MAX = 4096`, 요약 예산 `B_max = 512`) 밖의 초장문($N > 2,000$ 구획별 지속 호몰로지 `GloSA-sum` 병합 및 다익스트라 `TopoScore`)과 다중 문서 위상 정렬은 후속 확장 범위로 남아 있다.
