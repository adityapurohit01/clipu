-- Create Clipu core user profiles, brand kits, and job metadata tables with strict RLS
create table public.profiles (
  id             text primary key default auth.uid() references auth."user"(id) on delete cascade,
  email          text not null default '',
  full_name      text not null default '',
  plan_tier      text not null default 'free',
  credit_balance integer not null default 30,
  created_at     timestamptz not null default now(),
  updated_at     timestamptz not null default now()
);

alter table public.profiles enable row level security;

create policy "profiles_select_own" on public.profiles for select
  to authenticated using ((select auth.uid()) = id);
create policy "profiles_insert_own" on public.profiles for insert
  to authenticated with check ((select auth.uid()) = id);
create policy "profiles_update_own" on public.profiles for update
  to authenticated using ((select auth.uid()) = id)
  with check ((select auth.uid()) = id);

grant select on public.profiles to authenticated;
grant insert (id, email, full_name), update (email, full_name, updated_at) on public.profiles to authenticated;

create table public.brand_kits (
  id           uuid primary key default gen_random_uuid(),
  owner_id     text not null default auth.uid() references auth."user"(id) on delete cascade,
  name         text not null,
  accent_color text not null default '#E54826',
  font_family  text not null default 'Inter',
  logo_url     text,
  config       jsonb not null default '{}'::jsonb,
  created_at   timestamptz not null default now(),
  updated_at   timestamptz not null default now()
);

create index brand_kits_owner_idx on public.brand_kits (owner_id);
alter table public.brand_kits enable row level security;

create policy "brand_kits_select_own" on public.brand_kits for select
  to authenticated using ((select auth.uid()) = owner_id);
create policy "brand_kits_insert_own" on public.brand_kits for insert
  to authenticated with check ((select auth.uid()) = owner_id);
create policy "brand_kits_update_own" on public.brand_kits for update
  to authenticated using ((select auth.uid()) = owner_id)
  with check ((select auth.uid()) = owner_id);
create policy "brand_kits_delete_own" on public.brand_kits for delete
  to authenticated using ((select auth.uid()) = owner_id);

grant select, insert, update, delete on public.brand_kits to authenticated;

create table public.jobs (
  id           uuid primary key default gen_random_uuid(),
  owner_id     text not null default auth.uid() references auth."user"(id) on delete cascade,
  source_type  text not null,
  source_value text not null,
  status       text not null default 'queued',
  look_preset  text not null default 'classic',
  metadata     jsonb not null default '{}'::jsonb,
  created_at   timestamptz not null default now(),
  updated_at   timestamptz not null default now()
);

create index jobs_owner_idx on public.jobs (owner_id);
alter table public.jobs enable row level security;

create policy "jobs_select_own" on public.jobs for select
  to authenticated using ((select auth.uid()) = owner_id);
create policy "jobs_insert_own" on public.jobs for insert
  to authenticated with check ((select auth.uid()) = owner_id);
create policy "jobs_update_own" on public.jobs for update
  to authenticated using ((select auth.uid()) = owner_id)
  with check ((select auth.uid()) = owner_id);
create policy "jobs_delete_own" on public.jobs for delete
  to authenticated using ((select auth.uid()) = owner_id);

grant select, insert, update, delete on public.jobs to authenticated;
