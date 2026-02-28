using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;
using Techcore.Api.Models;
using Techcore.Api.Services;
using Techcore.Infrastructure.Identity;

namespace Techcore.Api.Controllers;

[ApiController]
[Route("api/auth")]
public sealed class AuthController : ControllerBase
{
    private readonly IUserStore _users;
    private readonly JwtTokenService _tokenService;

    public AuthController(IUserStore users, JwtTokenService tokenService)
    {
        _users = users;
        _tokenService = tokenService;
    }

    [HttpPost("register")]
    [AllowAnonymous]
    public async Task<ActionResult<AuthResponse>> Register([FromBody] RegisterRequest request)
    {
        if (string.IsNullOrWhiteSpace(request.Email) || string.IsNullOrWhiteSpace(request.Password))
        {
            return BadRequest("Email and password are required.");
        }

        var existing = await _users.FindByEmailAsync(request.Email);
        if (existing is not null)
        {
            return BadRequest("User already exists.");
        }

        var user = await _users.CreateAsync(request.Email, request.Password, new[] { "Customer" });
        var (token, expiresAtUtc) = await _tokenService.CreateTokenAsync(user);
        return Ok(new AuthResponse { Token = token, ExpiresAtUtc = expiresAtUtc });
    }

    [HttpPost("login")]
    [AllowAnonymous]
    public async Task<ActionResult<AuthResponse>> Login([FromBody] LoginRequest request)
    {
        var user = await _users.FindByEmailAsync(request.Email);
        if (user is null)
        {
            return Unauthorized("Invalid credentials.");
        }

        var valid = await _users.CheckPasswordAsync(user, request.Password);
        if (!valid)
        {
            return Unauthorized("Invalid credentials.");
        }

        var (token, expiresAtUtc) = await _tokenService.CreateTokenAsync(user);
        return Ok(new AuthResponse { Token = token, ExpiresAtUtc = expiresAtUtc });
    }
}
