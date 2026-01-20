# Auto Income – db

크롤링된 뉴스/커뮤니티 데이터를 수집·정제·청크화하고 임베딩하여 Qdrant에 적재하는 파이프라인입니다. FastAPI + SQLite + RQ + Redis + Qdrant 조합으로 동작합니다.

## 구성
- API: `api/server.py` — raw 수집 → clean → chunk → OpenAI 임베딩 → Qdrant upsert (RQ 큐 기반).
- 워커: `api/worker.py` — Redis 큐를 소비해 clean/chunk/임베딩/upsert 처리.
- 데이터 저장: SQLite(`api/market.db`), Qdrant(`docker-compose.yml`), Redis 큐(`docker-compose.yml`).
- 문서: `PIPELINE_STATUS.md`에 단계별 상태/규칙 정리.

## 준비물
- Python 3.9 (로컬 venv 사용 권장)
- Docker + docker compose (Qdrant, Redis)
- `.env` (API/워커에서 자동 로드): 필수 `OPENAI_API_KEY`, 선택 `QDRANT_URL`(기본 `http://localhost:6333`), `QDRANT_COLLECTION`(기본 `news_chunks`), `REDIS_URL`(기본 `redis://localhost:6379/0`), `QUEUE_NAME`, `QUEUE_TIMEOUT`, `EMBEDDING_MODEL` 등.

## 실행
```bash
cd api
source venv/bin/activate
pip install -r requirements.txt  # 최초 1회
../scripts/run_dev.sh            # redis/qdrant 기동 + uvicorn + RQ 워커 동시 실행
```
종료는 Ctrl+C. docker 권한이 필요합니다.

### 수동 실행 (대안)
1) `docker compose up -d redis qdrant`
2) 서버: `uvicorn server:app --host 0.0.0.0 --port 8001 --reload`
3) 워커: `python worker.py` (별도 터미널)

## API 메모
- `/insert/news`, `/insert/batch/news`: raw 저장 후 큐에 clean→chunk→임베딩→Qdrant 업서트 작업 enqueue.
- `/reembed`: 기존 `text_chunks`를 limit/offset 범위로 다시 임베딩해 Qdrant에 업서트(큐에 enqueue).

## 데이터/로그
- SQLite: `api/market.db`
- Qdrant/Redis 데이터: `qdrant_data/`, `redis_data/` (git ignore)
- venv: 루트/`api` 모두 git ignore

## 향후 작업(서버 배포 시)
- API/워커용 Dockerfile 추가 후 compose에 서비스 정의(api-server, api-worker) → GitHub Actions 등 CI에서 이미지 빌드/푸시 → 서버에서 `docker compose pull && docker compose up -d`로 롤아웃.
- 필요 시 Qdrant 클라이언트/서버 버전 맞추기(현재 클라이언트 1.11.0, 서버 1.10.0으로 경고 없음).
