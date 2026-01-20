import os

# macOS fork safety for Objective-C libs (avoids NSNumber init crash in forked workers)
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

from dotenv import load_dotenv
from redis import Redis
from rq import SimpleWorker, Queue

load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
QUEUE_NAME = os.getenv("QUEUE_NAME", "default")


def main():
    redis_conn = Redis.from_url(REDIS_URL)
    queue = Queue(QUEUE_NAME, connection=redis_conn)
    # SimpleWorker avoids fork() to prevent macOS objc fork safety crashes
    worker = SimpleWorker([queue], connection=redis_conn)
    worker.work()


if __name__ == "__main__":
    main()
