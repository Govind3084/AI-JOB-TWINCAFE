import asyncio

import pytest

from app import inference, repo, worker


def with_pool(settings, scenario):
    async def main():
        async with repo.make_pool(settings.database_url) as pool:
            await scenario(pool)
    asyncio.run(main())


async def submit(pool, simulate=None):
    job, _ = await repo.create_job(pool, "https://example.com/a.mp4", simulate, None, 3)
    return job["id"]


async def run_until_finished(settings, pool, job_id):
    stop = asyncio.Event()
    task = asyncio.create_task(worker.run(settings, stop))
    try:
        async with asyncio.timeout(10):
            while (job := await repo.get_job(pool, job_id))["status"] not in ("succeeded", "failed"):
                await asyncio.sleep(0.02)
        return job
    finally:
        stop.set()
        await task


@pytest.mark.parametrize("simulate,status,attempts", [
    (None, "succeeded", 1),
    ("flaky", "succeeded", 2),
    ("transient_error", "failed", 3),
    ("permanent_error", "failed", 1),
    ("hang", "failed", 3),
])
def test_outcomes(settings, simulate, status, attempts):
    async def scenario(pool):
        job = await run_until_finished(settings, pool, await submit(pool, simulate))
        assert (job["status"], job["attempts"]) == (status, attempts)
        assert job["lease_token"] is None
    with_pool(settings, scenario)


def test_concurrent_claims_never_overlap(settings):
    async def scenario(pool):
        for _ in range(20):
            await submit(pool)
        claimed = await asyncio.gather(*(repo.claim_job(pool, 30) for _ in range(30)))
        ids = [job["id"] for job in claimed if job]
        assert len(ids) == len(set(ids)) == 20
    with_pool(settings, scenario)


def test_crashed_worker_is_recovered_and_fenced(settings):
    async def scenario(pool):
        job_id = await submit(pool)
        dead = await repo.claim_job(pool, 0.1)  # claimed, then the worker "dies"
        await asyncio.sleep(0.2)
        new = await repo.claim_job(pool, 30)
        assert new["id"] == job_id and new["attempts"] == 2
        assert not await repo.succeed(pool, dead, {"stale": True})
        assert await repo.succeed(pool, new, {"ok": True})
        assert (await repo.get_job(pool, job_id))["result"] == {"ok": True}
    with_pool(settings, scenario)


def test_crash_on_final_attempt_ends_failed(settings):
    async def scenario(pool):
        job_id = await submit(pool)
        for _ in range(3):
            assert await repo.claim_job(pool, 0.05)
            await asyncio.sleep(0.1)
        assert await repo.claim_job(pool, 30) is None
        assert await repo.fail_exhausted(pool) == [job_id]
        assert (await repo.get_job(pool, job_id))["status"] == "failed"
    with_pool(settings, scenario)


def test_heartbeat_keeps_long_job_owned(settings):
    settings.mock_seconds, settings.job_timeout_seconds = 1.5, 5  # > 0.6s lease

    async def scenario(pool):
        job_id = await submit(pool)
        stop = asyncio.Event()
        workers = [asyncio.create_task(worker.run(settings, stop)) for _ in range(2)]
        await asyncio.sleep(2.2)
        job = await repo.get_job(pool, job_id)
        stop.set()
        await asyncio.gather(*workers)
        assert (job["status"], job["attempts"]) == ("succeeded", 1)
    with_pool(settings, scenario)


def test_shutdown_releases_job_without_spending_attempt(settings):
    async def scenario(pool):
        job_id = await submit(pool, "hang")
        stop = asyncio.Event()
        task = asyncio.create_task(worker.run(settings, stop))
        while (await repo.get_job(pool, job_id))["status"] != "processing":
            await asyncio.sleep(0.02)
        stop.set()
        await task
        job = await repo.get_job(pool, job_id)
        assert (job["status"], job["attempts"]) == ("queued", 0)
    with_pool(settings, scenario)


def test_unexpected_error_is_not_exposed(settings, monkeypatch):
    async def boom(job, seconds):
        raise RuntimeError("secret-token")
    monkeypatch.setattr(inference, "analyze", boom)

    async def scenario(pool):
        job = await run_until_finished(settings, pool, await submit(pool))
        assert job["error"] == "internal error (RuntimeError)"
    with_pool(settings, scenario)
