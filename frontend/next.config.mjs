/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  env: {
    AMPLIFY_BACKEND_URL: process.env.AMPLIFY_BACKEND_URL || "",
    AMPLIFY_BACKEND_PUBLISHABLE_KEY: process.env.AMPLIFY_BACKEND_PUBLISHABLE_KEY || "",
    NEXT_PUBLIC_API_BASE:
      process.env.NEXT_PUBLIC_API_BASE || process.env.NEXT_PUBLIC_API_URL || "",
    NEXT_PUBLIC_API_URL:
      process.env.NEXT_PUBLIC_API_URL || process.env.NEXT_PUBLIC_API_BASE || "",
    NEXT_PUBLIC_SITE_URL: process.env.NEXT_PUBLIC_SITE_URL || "https://clipu.amplify.app",
  },
};

export default nextConfig;
