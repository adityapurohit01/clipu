/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  env: {
    AMPLIFY_BACKEND_URL: process.env.AMPLIFY_BACKEND_URL || "",
    AMPLIFY_BACKEND_PUBLISHABLE_KEY: process.env.AMPLIFY_BACKEND_PUBLISHABLE_KEY || "",
  },
};

export default nextConfig;
