# The server hands out the website as plain files and scores photos (/check, /predict). None of that needs the training
# stack, and a small image wakes faster on hosts that put idle services to sleep.
FROM python:3.12-slim AS build

RUN python -m venv /venv
ENV PATH="/venv/bin:$PATH" PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

COPY setup.py MANIFEST.in README.md CHANGES.txt production.ini ./
COPY commands ./commands
COPY lesnet ./lesnet
RUN pip install .

# Everything is fetched and built HERE, never while a visitor waits, and a missing dependency or a dead release
# address fails the build, loudly: the pages, then a real photo's worth of pixels through the website's checker and
# through /predict. Both use the one model in models/spot.
RUN python -m commands.build_site --out www
RUN python -c "from lesnet import spot; r = spot.desk.check(bytes(spot.PHOTO_BYTES)); print('checker OK:', r['kind'], r['ms'], 'ms')"
RUN python -c "import lesnet.views.api as api; p = api._get_predictor(); \
import numpy; r = p.predict(numpy.full((400, 600, 3), 160, 'u1')); print('predictor OK:', type(p).__name__, sorted(r))"

# The installed package is the one that runs; a second copy in /app would only shadow it.
RUN rm -rf lesnet commands build *.egg-info setup.py MANIFEST.in README.md CHANGES.txt


FROM python:3.12-slim

RUN useradd --create-home appuser
ENV PATH="/venv/bin:$PATH" PYTHONUNBUFFERED=1
WORKDIR /app
# Bytecode was compiled when pip installed the packages, so nothing is compiled while the service wakes.
COPY --from=build --chown=appuser:appuser /venv /venv
COPY --from=build --chown=appuser:appuser /app /app
USER appuser

EXPOSE 6543

CMD ["python", "-m", "lesnet.serve", "www"]
