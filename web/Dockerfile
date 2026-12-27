# web/Dockerfile
#
# The Next.js app as a standalone Node server. It forwards /api/* to the Python API at RAG_API_URL.
#
#   docker build -t codebase-rag-web web

FROM node:24.24.0-trixie-slim AS build
ENV NEXT_TELEMETRY_DISABLED=1
WORKDIR /web
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM node:24.24.0-trixie-slim
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    HOSTNAME=0.0.0.0 \
    PORT=3000
WORKDIR /web
COPY --from=build --chown=node:node /web/.next/standalone ./
COPY --from=build --chown=node:node /web/.next/static ./.next/static
USER node
EXPOSE 3000
CMD ["node", "server.js"]
