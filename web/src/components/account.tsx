// web/src/components/account.tsx
"use client";

import { useEffect, useState } from "react";
import { Button, buttonVariants } from "@/components/ui/button";
import { request, type Me } from "@/lib/api";

/** GitHub sign-in, shown only when the API has an OAuth app configured. */
export function Account() {
  const [me, setMe] = useState<Me | null>(null);

  useEffect(() => {
    request<Me>("/auth/me")
      .then(setMe)
      .catch(() => setMe(null)); // no API yet: the workspace already says so
  }, []);

  if (!me?.configured) return null;

  if (!me.user) {
    // A full page load, not fetch or <Link>: this is an API route, and GitHub's consent page opens in this tab.
    return (
      // eslint-disable-next-line @next/next/no-html-link-for-pages -- an API route, not a page
      <a className={buttonVariants({ variant: "outline" })} href={`/api/auth/github/login?next=${encodeURIComponent("/")}`}>
        Sign in with GitHub
      </a>
    );
  }

  const user = me.user;
  async function signOut() {
    await request("/auth/logout", undefined, "POST").catch(() => undefined);
    // Threads and private repos belong to the account, so start over from a clean page.
    window.location.reload();
  }

  return (
    <div className="flex items-center gap-2 text-sm">
      {/* eslint-disable-next-line @next/next/no-img-element -- a 24 px avatar from GitHub needs no optimising */}
      {user.avatar_url ? <img src={user.avatar_url} alt="" className="size-6 rounded-full" /> : null}
      <span className="font-medium" title={user.name ?? undefined}>
        {user.login}
      </span>
      <Button variant="ghost" size="sm" onClick={() => void signOut()}>
        Sign out
      </Button>
    </div>
  );
}
