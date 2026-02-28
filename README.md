# TechCore Technologies Application (MVP)

This repository contains a clean-architecture .NET backend and a React + Tailwind frontend for the TechCore marketplace MVP.

## Solution Structure
- `src/Techcore.Api` - ASP.NET Web API (JWT auth, RBAC, product/cart/order endpoints)
- `src/Techcore.Web` - ASP.NET MVC shell
- `src/Techcore.Core` - Domain entities and enums
- `src/Techcore.Application` - Interfaces, DTOs, services
- `src/Techcore.Infrastructure` - EF Core, Identity, Mongo options, repository implementations
- `frontend` - React + TypeScript + Tailwind UI

## Prerequisites
- .NET SDK (10.0)
- Node.js 18+
- SQL Server (localdb ok) or update connection string
- MongoDB Atlas connection string (for future expansions)

## Configure
- Update `src/Techcore.Api/appsettings.json`:
  - `ConnectionStrings:SqlServer`
  - `Jwt:Key` (use a long random secret)
  - `Mongo:ConnectionString`

## Run Backend
- API:
  - `dotnet run --project src/Techcore.Api/Techcore.Api.csproj`
- MVC shell:
  - `dotnet run --project src/Techcore.Web/Techcore.Web.csproj`

## Run Frontend
- `cd frontend`
- `npm install`
- `npm run dev`

Set the API base URL with `VITE_API_URL` if needed.
