import type { NextConfig } from "next";

const isDev = process.env.NODE_ENV === "development";

const nextConfig: NextConfig = {
  output: "export",
  trailingSlash: true,
  images: {
    unoptimized: true,
  },
  ...(isDev
    ? {
        async rewrites() {
          const apiOrigin = process.env.NEXT_PUBLIC_API_ORIGIN || "http://127.0.0.1:8000";
          return [
            { source: "/api/:path*", destination: `${apiOrigin}/api/:path*` },
            { source: "/health", destination: `${apiOrigin}/health` },
            { source: "/status", destination: `${apiOrigin}/status` },
            { source: "/analyze", destination: `${apiOrigin}/analyze` },
            { source: "/predict", destination: `${apiOrigin}/predict` },
            { source: "/reviews", destination: `${apiOrigin}/reviews` },
            { source: "/docs", destination: `${apiOrigin}/docs` },
            { source: "/openapi.json", destination: `${apiOrigin}/openapi.json` },
          ];
        },
      }
    : {}),
};

export default nextConfig;
