--[[
  bizhawk_bridge.lua — Retrotranslate BizHawk ↔ Python bridge (Task 1.1)

  Runs inside BizHawk's Lua Console (Tools -> Lua Console -> Run Script).
  Exposes emulator state and native frame captures to the Python backend over
  a localhost TCP socket using newline-delimited JSON (JSON-Lines), per
  docs/02-bizhawk-bridge.md.

  ---------------------------------------------------------------------------
  Protocol (see docs/02-bizhawk-bridge.md)
    Requests (backend -> bridge): {"id": N, "cmd": "...", ...args}
    Responses (bridge -> backend): {"id": N, "ok": true|false, "data"|"error": ...}
    Events    (bridge -> backend): {"event": "...", ...}

  Implemented in Task 1.1:
    - get_rom_info   -> name/hash/system/width/height/domains
    - capture_frame  -> native-resolution PNG path + frame number + dimensions
    - rom_loaded     -> async event when gameinfo.getromhash() changes
                        (also replayed to a client that connects late)

  Implemented in Task 2.1:
    - read_memory     -> base64-encoded slice of a memory domain range
    - snapshot_domain -> full-domain dump written to a temp .bin file
    - set_watches     -> register ranges polled every interval_frames frames
    - memory_changed  -> async event when a watch's bytes change and stay
                         stable for stabilize_frames consecutive checks

  Deferred (returns a clean error until then):
    - draw_osd

  ---------------------------------------------------------------------------
  Configuration
    PORT = 8766. Chosen because 8765 is reserved for the overlay WebSocket
    (ws://127.0.0.1:8765/ws per docs/01-architecture.md). The spec does not
    fix a bridge port; the Python BridgeClient (Task 1.2) must match this.

  ---------------------------------------------------------------------------
  BizHawk API assumptions (AGENTS.md rule 3 — stated clearly, guarded with
  pcall so a missing/renamed API degrades instead of crashing the loop):
    - socket (LuaSocket)               : `require("socket")` non-blocking TCP
                                       server on 127.0.0.1:8766 (preferred).
    - comm.socketServer*             : BizHawk built-in client fallback when
                                       launched with --socket_ip/--socket_port.
    - gameinfo.getromname/getromhash : spec-mandated.
    - client.bufferwidth/height      : spec-mandated (native resolution).
    - client.screenshot(path)        : spec-mandated native PNG capture.
    - emu.framecount()               : current frame number.
    - emu.getsystemid()              : current system ID (e.g. "SNES").
    - memory.getmemorydomainlist()   : spec-mandated domain names.
    - memory.getmemorydomainsize(d)  : domain byte size.
    - memory.readbyte(a)             : single-byte read (Task 2.1).
    - memory.usememorydomain(d)      : switch the active domain for reads.
    - memory.getmemorydomain()       : current domain name (restored after).
    - io.open/io.write               : snapshot_domain temp-file dumps.
    - console.log()                  : optional logging sink.

  ---------------------------------------------------------------------------
  Lifecycle
    - The script owns a `while true do ... emu.frameadvance() end` loop so
      socket polling never blocks the game (docs/02 caveat #1).
    - One client connection at a time; a new accept replaces the old one
      (the backend auto-reconnects per Task 1.2).
    - Re-running the script stops the previous instance and starts fresh.
    - To stop without re-running: set Retrotranslate.stop = true in the
      Lua Console.
]]

local PORT = 8766

-- Shared control table: survives script re-runs so a stale loop can be told
-- to exit, and lets the console stop the bridge.
if _G.Retrotranslate and _G.Retrotranslate.stop == false then
  _G.Retrotranslate.stop = true -- signal any stale loop to exit
end
-- Always a fresh table: the stale loop keeps its own reference (now stopped),
-- and re-running must not resurrect it by reusing the same table.
local RT = { stop = false }
_G.Retrotranslate = RT

-- ===========================================================================
-- Logging
-- ===========================================================================
local function log(fmt, ...)
  local msg = (fmt and string.format(fmt, ...)) or ""
  msg = "[Retrotranslate] " .. msg
  if console and console.log then
    local ok = pcall(console.log, msg)
    if ok then return end
  end
  if gui and gui.addmessage then
    pcall(gui.addmessage, msg)
  end
end

-- ===========================================================================
-- Minimal JSON (BizHawk's Lua has no guaranteed cjson)
-- ===========================================================================
local function utf8_char(cp)
  if cp < 0x80 then
    return string.char(cp)
  elseif cp < 0x800 then
    return string.char(0xC0 + math.floor(cp / 64), 0x80 + (cp % 64))
  elseif cp < 0x10000 then
    return string.char(0xE0 + math.floor(cp / 4096),
                       0x80 + (math.floor(cp / 64) % 64),
                       0x80 + (cp % 64))
  else
    return string.char(0xF0 + math.floor(cp / 262144),
                       0x80 + (math.floor(cp / 4096) % 64),
                       0x80 + (math.floor(cp / 64) % 64),
                       0x80 + (cp % 64))
  end
end

local JSON = {}

function JSON.encode(v)
  local t = type(v)
  if v == nil then
    return "null"
  elseif t == "boolean" then
    return v and "true" or "false"
  elseif t == "number" then
    if v ~= v or v == math.huge or v == -math.huge then return "null" end
    if v == math.floor(v) and math.abs(v) < 2^53 then
      return string.format("%d", v)
    end
    return string.format("%.17g", v)
  elseif t == "string" then
    local out = {}
    out[1] = '"'
    for i = 1, #v do
      local c = v:sub(i, i)
      local b = v:byte(i)
      if c == '"' then out[#out + 1] = '\\"'
      elseif c == "\\" then out[#out + 1] = "\\\\"
      elseif b == 8 then out[#out + 1] = "\\b"
      elseif b == 9 then out[#out + 1] = "\\t"
      elseif b == 10 then out[#out + 1] = "\\n"
      elseif b == 13 then out[#out + 1] = "\\r"
      elseif b == 12 then out[#out + 1] = "\\f"
      elseif b < 32 then out[#out + 1] = string.format("\\u%04x", b)
      else out[#out + 1] = c
      end
    end
    out[#out + 1] = '"'
    return table.concat(out)
  elseif t == "table" then
    -- Empty table defaults to JSON object "{}" (e.g., empty domains map).
    if next(v) == nil then
      return "{}"
    end
    -- Array when keys are exactly 1..n; otherwise object.
    local n, is_arr = 0, true
    for k in pairs(v) do
      if type(k) ~= "number" or k ~= math.floor(k) or k < 1 then
        is_arr = false
        break
      end
      n = n + 1
    end
    is_arr = is_arr and (n == #v)
    local out = {}
    if is_arr then
      out[1] = "["
      for i = 1, n do
        if i > 1 then out[#out + 1] = "," end
        out[#out + 1] = JSON.encode(v[i])
      end
      out[#out + 1] = "]"
    else
      out[1] = "{"
      local first = true
      for k, val in pairs(v) do
        if not first then out[#out + 1] = "," end
        first = false
        out[#out + 1] = JSON.encode(tostring(k))
        out[#out + 1] = ":"
        out[#out + 1] = JSON.encode(val)
      end
      out[#out + 1] = "}"
    end
    return table.concat(out)
  end
  return "null"
end

function JSON.decode(str)
  local pos, len = 1, #str

  local function fail(msg)
    return nil, msg .. " (at byte " .. pos .. ")"
  end

  local function skip_ws()
    while pos <= len do
      local c = str:sub(pos, pos)
      if c == " " or c == "\t" or c == "\r" or c == "\n" then
        pos = pos + 1
      else
        break
      end
    end
  end

  local parse_value -- forward

  local function parse_string()
    if str:sub(pos, pos) ~= '"' then return fail("expected string") end
    local out, i = {}, pos + 1
    while true do
      if i > len then return fail("unterminated string") end
      local c = str:sub(i, i)
      if c == '"' then
        pos = i + 1
        return table.concat(out)
      elseif c == "\\" then
        local e = str:sub(i + 1, i + 1)
        if e == '"' then out[#out + 1] = '"'
        elseif e == "\\" then out[#out + 1] = "\\"
        elseif e == "/" then out[#out + 1] = "/"
        elseif e == "b" then out[#out + 1] = "\b"
        elseif e == "f" then out[#out + 1] = "\f"
        elseif e == "n" then out[#out + 1] = "\n"
        elseif e == "r" then out[#out + 1] = "\r"
        elseif e == "t" then out[#out + 1] = "\t"
        elseif e == "u" then
          local cp = tonumber(str:sub(i + 2, i + 5), 16)
          if not cp then return fail("bad \\u escape") end
          i = i + 4
          if cp >= 0xD800 and cp <= 0xDBFF
             and str:sub(i + 1, i + 2) == "\\u" then
            local lo = tonumber(str:sub(i + 3, i + 6), 16)
            if lo then
              cp = 0x10000 + (cp - 0xD800) * 0x400 + (lo - 0xDC00)
              i = i + 6
            end
          end
          out[#out + 1] = utf8_char(cp)
        else
          return fail("bad escape \\" .. e)
        end
        i = i + 1
      else
        out[#out + 1] = c
        i = i + 1
      end
    end
  end

  local function parse_number()
    local i = pos
    if str:sub(i, i) == "-" then i = i + 1 end
    while i <= len and str:sub(i, i):match("%d") do i = i + 1 end
    if str:sub(i, i) == "." then
      i = i + 1
      while i <= len and str:sub(i, i):match("%d") do i = i + 1 end
    end
    if str:sub(i, i):match("[eE]") then
      i = i + 1
      if str:sub(i, i):match("[+-]") then i = i + 1 end
      while i <= len and str:sub(i, i):match("%d") do i = i + 1 end
    end
    local n = tonumber(str:sub(pos, i - 1))
    if not n then return fail("bad number") end
    pos = i
    return n
  end

  local function parse_array()
    local out = {}
    pos = pos + 1 -- consume '['
    skip_ws()
    if str:sub(pos, pos) == "]" then
      pos = pos + 1
      return out
    end
    while true do
      local v, e = parse_value()
      if not v and e then return nil, e end
      out[#out + 1] = v
      skip_ws()
      local c = str:sub(pos, pos)
      if c == "," then
        pos = pos + 1
      elseif c == "]" then
        pos = pos + 1
        return out
      else
        return fail("expected ',' or ']'")
      end
    end
  end

  local function parse_object()
    local out = {}
    pos = pos + 1 -- consume '{'
    skip_ws()
    if str:sub(pos, pos) == "}" then
      pos = pos + 1
      return out
    end
    while true do
      skip_ws()
      local k, e = parse_string()
      if not k and e then return nil, e end
      skip_ws()
      if str:sub(pos, pos) ~= ":" then return fail("expected ':'") end
      pos = pos + 1
      skip_ws()
      local v, e2 = parse_value()
      if not v and e2 then return nil, e2 end
      out[k] = v
      skip_ws()
      local c = str:sub(pos, pos)
      if c == "," then
        pos = pos + 1
      elseif c == "}" then
        pos = pos + 1
        return out
      else
        return fail("expected ',' or '}'")
      end
    end
  end

  parse_value = function()
    skip_ws()
    local c = str:sub(pos, pos)
    if c == "{" then return parse_object()
    elseif c == "[" then return parse_array()
    elseif c == '"' then return parse_string()
    elseif str:sub(pos, pos + 3) == "true" then pos = pos + 4; return true
    elseif str:sub(pos, pos + 4) == "false" then pos = pos + 5; return false
    elseif str:sub(pos, pos + 3) == "null" then pos = pos + 4; return nil
    elseif c == "-" or (c:match("%d")) then return parse_number()
    end
    return fail("unexpected token '" .. c .. "'")
  end

  local v, e = parse_value()
  if e then return nil, e end
  return v
end

-- ===========================================================================
-- Base64 (used by the Task 2.1 memory commands: read_memory/memory_changed)
-- ===========================================================================
local B64_ALPHABET =
  "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"

local B64_LOOKUP = {}
for i = 1, #B64_ALPHABET do
  B64_LOOKUP[B64_ALPHABET:sub(i, i)] = i - 1
end

local function base64_decode(str)
  local clean = str:gsub("[^%w+/=]", "")
  local out = {}
  local i = 1
  local n = #clean
  while i <= n do
    local a = B64_LOOKUP[clean:sub(i, i)] or 0
    local b = B64_LOOKUP[clean:sub(i + 1, i + 1)] or 0
    local c_ch = clean:sub(i + 2, i + 2)
    local d_ch = clean:sub(i + 3, i + 3)
    local c = B64_LOOKUP[c_ch] or 0
    local d = B64_LOOKUP[d_ch] or 0
    out[#out + 1] = string.char(a * 4 + math.floor(b / 16))
    if c_ch ~= "=" and c_ch ~= "" then
      out[#out + 1] = string.char((b % 16) * 16 + math.floor(c / 4))
    end
    if d_ch ~= "=" and d_ch ~= "" then
      out[#out + 1] = string.char((c % 4) * 64 + d)
    end
    i = i + 4
  end
  return table.concat(out)
end

local function base64_encode(data)
  local out = {}
  local i = 1
  local n = #data
  while i <= n do
    local b1, b2, b3 = data:byte(i, i + 2)
    local c1 = math.floor(b1 / 4)
    local c2 = (b1 % 4) * 16 + (b2 and math.floor(b2 / 16) or 0)
    local c3 = b2 and ((b2 % 16) * 4 + (b3 and math.floor(b3 / 64) or 0)) or nil
    local c4 = b3 and (b3 % 64) or nil
    out[#out + 1] = B64_ALPHABET:sub(c1 + 1, c1 + 1)
      .. B64_ALPHABET:sub(c2 + 1, c2 + 1)
      .. (c3 and B64_ALPHABET:sub(c3 + 1, c3 + 1) or "=")
      .. (c4 and B64_ALPHABET:sub(c4 + 1, c4 + 1) or "=")
    i = i + 3
  end
  return table.concat(out)
end

-- ===========================================================================
-- Safe BizHawk API wrappers
-- ===========================================================================
local function try(fn, ...)
  if fn == nil then return nil end
  local ok, a = pcall(fn, ...)
  if ok then return a end
  return nil
end

local function domain_sizes()
  local out = {}
  local list = try(memory and memory.getmemorydomainlist)
  if type(list) ~= "table" then return out end
  for _, name in pairs(list) do
    local size = 0
    if memory and memory.getmemorydomainsize then
      size = try(memory.getmemorydomainsize, name) or 0
    end
    out[name] = size -- 0 means "unknown on this build"
  end
  return out
end

local function detect_system()
  if emu and emu.getsystemid then
    local s = try(emu.getsystemid)
    if type(s) == "string" and s ~= "" then return s end
  end
  if client and client.getsystem then
    local s = try(client.getsystem)
    if type(s) == "string" and s ~= "" then return s end
  end
  return "Unknown"
end

local function rom_info()
  local name = try(gameinfo and gameinfo.getromname) or "Unknown"
  local hash = try(gameinfo and gameinfo.getromhash) or ""
  return {
    name = name,
    hash = hash,
    system = detect_system(),
    width = try(client and client.bufferwidth) or 0,
    height = try(client and client.bufferheight) or 0,
    domains = domain_sizes(),
  }
end

local function temp_dir()
  local d = (os and os.getenv and (os.getenv("TEMP") or os.getenv("TMP"))) or "."
  return (d:gsub("[\\/]+$", ""))
end

-- ===========================================================================
-- Memory helpers (Task 2.1)
-- ===========================================================================
local function find_domain(name)
  if type(name) ~= "string" then return nil end
  local list = try(memory and memory.getmemorydomainlist)
  if type(list) ~= "table" then return nil end
  for _, d in pairs(list) do
    if d == name then return d end
  end
  return nil
end

-- Reads `length` bytes from `domain` at `addr` into a Lua string, restoring
-- the previously active memory domain afterwards.
local function read_range(domain, addr, length)
  local prev = try(memory and memory.getmemorydomain)
  if memory and memory.usememorydomain then
    memory.usememorydomain(domain)
  end
  local chunks, parts = {}, {}
  local i = 0
  while i < length do
    local n = math.min(4096, length - i)
    for j = 0, n - 1 do
      parts[#parts + 1] = string.char(memory.readbyte(addr + i + j))
    end
    chunks[#chunks + 1] = table.concat(parts)
    parts = {}
    i = i + n
  end
  if prev and memory and memory.usememorydomain then
    memory.usememorydomain(prev)
  end
  return table.concat(chunks)
end

local function write_range(domain, addr, data)
  local prev = try(memory and memory.getmemorydomain)
  if memory and memory.usememorydomain then
    memory.usememorydomain(domain)
  end
  for i = 1, #data do
    memory.writebyte(addr + i - 1, data:byte(i))
  end
  if prev and memory and memory.usememorydomain then
    memory.usememorydomain(prev)
  end
end

-- ===========================================================================
-- Shared bridge state (declared before handlers so they can close over it)
-- ===========================================================================
local state = {
  conn = nil,
  buf = "",
  last_hash = nil,
  last_rom_event = nil,
  watches = nil,        -- array of watch tables (Task 2.1)
  watch_interval = 0,   -- frames between watch polls
  watch_stabilize = 0,  -- consecutive stable checks before firing
  watch_next_frame = 0,
}

-- ===========================================================================
-- Command handlers
-- ===========================================================================
local NOT_YET = "not implemented yet (see docs/05-roadmap-and-tasks.md)"

local handlers = {
  get_rom_info = function(_msg)
    return true, rom_info()
  end,

  capture_frame = function(_msg)
    local path = temp_dir() .. "/retrotranslate_frame.png"
    local ok, err = pcall(client.screenshot, path)
    if not ok then
      return false, "client.screenshot failed: " .. tostring(err)
    end
    return true, {
      frame = try(emu and emu.framecount) or 0,
      path = path,
      width = try(client and client.bufferwidth) or 0,
      height = try(client and client.bufferheight) or 0,
    }
  end,

  read_memory = function(msg)
    local domain = msg.domain
    if find_domain(domain) == nil then
      return false, "Unknown memory domain: " .. tostring(domain)
    end
    local addr = math.floor(tonumber(msg.addr) or -1)
    local length = math.floor(tonumber(msg.length) or -1)
    if addr < 0 or length < 1 then
      return false, "read_memory: addr must be >= 0 and length >= 1"
    end
    local size = try(memory.getmemorydomainsize, domain)
    if size and addr + length > size then
      return false, string.format(
        "read_memory: range %d+%d exceeds domain '%s' (size %d)",
        addr, length, domain, size)
    end
    return true, {
      domain = domain,
      addr = addr,
      bytes_b64 = base64_encode(read_range(domain, addr, length)),
    }
  end,

  write_memory = function(msg)
    local domain = msg.domain
    if find_domain(domain) == nil then
      return false, "Unknown memory domain: " .. tostring(domain)
    end
    local addr = math.floor(tonumber(msg.addr) or -1)
    if addr < 0 or type(msg.bytes_b64) ~= "string" then
      return false, "write_memory: addr must be >= 0 and bytes_b64 must be a string"
    end
    local data = base64_decode(msg.bytes_b64)
    if #data < 1 then
      return false, "write_memory: decoded payload is empty"
    end
    local size = try(memory.getmemorydomainsize, domain)
    if size and addr + #data > size then
      return false, string.format(
        "write_memory: range %d+%d exceeds domain '%s' (size %d)",
        addr, #data, domain, size)
    end
    write_range(domain, addr, data)
    return true, { domain = domain, addr = addr, written = #data }
  end,

  snapshot_domain = function(msg)
    local domain = msg.domain
    if find_domain(domain) == nil then
      return false, "Unknown memory domain: " .. tostring(domain)
    end
    local size = try(memory.getmemorydomainsize, domain)
    if not size or size < 1 then
      return false, "snapshot_domain: unknown size for domain '"
        .. tostring(domain) .. "'"
    end
    local safe = tostring(domain):gsub("[^%w]", "_")
    local path = temp_dir() .. "/rt_snap_" .. safe .. ".bin"
    local f, ferr = io.open(path, "wb")
    if not f then
      return false, "snapshot_domain: cannot open " .. path .. ": " .. tostring(ferr)
    end
    local prev = try(memory and memory.getmemorydomain)
    if memory and memory.usememorydomain then memory.usememorydomain(domain) end
    local okw, off = true, 0
    while off < size and okw do
      local n = math.min(65536, size - off)
      local parts = {}
      for j = 0, n - 1 do
        parts[#parts + 1] = string.char(memory.readbyte(off + j))
      end
      local wok, werr = pcall(f.write, f, table.concat(parts))
      okw = wok
      if not wok then ferr = werr end
      off = off + n
    end
    pcall(f.close, f)
    if prev and memory and memory.usememorydomain then memory.usememorydomain(prev) end
    if not okw then
      return false, "snapshot_domain: write failed: " .. tostring(ferr)
    end
    return true, { domain = domain, size = size, path = path }
  end,

  set_watches = function(msg)
    local interval = math.floor(tonumber(msg.interval_frames) or 0)
    if interval < 1 then
      return false, "set_watches: interval_frames must be >= 1"
    end
    local stabilize = math.floor(tonumber(msg.stabilize_frames) or interval)
    if stabilize < 1 then stabilize = 1 end
    local list = msg.watches
    if type(list) ~= "table" then
      return false, "set_watches: 'watches' must be an array"
    end
    local new = {}
    for _, w in ipairs(list) do
      if type(w) ~= "table" or type(w.id) ~= "string" or w.id == "" then
        return false, "set_watches: each watch needs a non-empty string 'id'"
      end
      local domain = w.domain
      if find_domain(domain) == nil then
        return false, "Unknown memory domain: " .. tostring(domain)
      end
      local addr = math.floor(tonumber(w.addr) or -1)
      local length = math.floor(tonumber(w.length) or -1)
      if addr < 0 or length < 1 then
        return false, "set_watches: watch '" .. w.id .. "' has invalid addr/length"
      end
      local size = try(memory.getmemorydomainsize, domain)
      if size and addr + length > size then
        return false, string.format(
          "set_watches: watch '%s' range %d+%d exceeds domain '%s' (size %d)",
          w.id, addr, length, domain, size)
      end
      -- Seed the baseline now so the first poll after registration is not
      -- mistaken for a change (otherwise every watch fires once immediately).
      local okr, base = pcall(read_range, domain, addr, length)
      new[#new + 1] = {
        id = w.id, domain = domain, addr = addr, length = length,
        last = okr and base or nil, pending = nil, pending_count = 0,
      }
    end
    state.watches = new
    state.watch_interval = interval
    state.watch_stabilize = stabilize
    state.watch_next_frame = (try(emu and emu.framecount) or 0) + interval
    return true, {
      interval_frames = interval,
      stabilize_frames = stabilize,
      watches = #new,
    }
  end,

  draw_osd = function() return false, NOT_YET end,
}

-- ===========================================================================
-- Connection state + IO (state table declared above, before the handlers)
-- ===========================================================================
local function drop_conn()
  if state.conn then
    pcall(state.conn.close, state.conn)
    state.conn = nil
  end
  state.buf = ""
end

-- Transport-specific event sink. Each transport replaces this with its own
-- sender (LuaSocket: direct send; comm client: queue into the outbox).
local emit_event = function(_ev) end

local function send(obj)
  if not state.conn then return false end
  local line = JSON.encode(obj) .. "\n"
  local ok, err = pcall(state.conn.send, state.conn, line)
  if not ok then
    log("send failed: %s", tostring(err))
    drop_conn()
    return false
  end
  return true
end

local function dispatch(msg)
  if type(msg) ~= "table" then
    send({ id = nil, ok = false, error = "request is not a JSON object" })
    return
  end
  local id = msg.id
  local cmd = msg.cmd
  if type(cmd) ~= "string" then
    send({ id = id, ok = false, error = "missing or invalid 'cmd'" })
    return
  end
  local handler = handlers[cmd]
  if not handler then
    send({ id = id, ok = false, error = "Unknown command: " .. cmd })
    return
  end
  local ok, res, err = pcall(handler, msg)
  if not ok then
    send({ id = id, ok = false, error = tostring(res) })
  elseif res == true then
    send({ id = id, ok = true, data = err })
  else
    send({ id = id, ok = false, error = tostring(err) })
  end
end

local function handle_line(line)
  local msg, jerr = JSON.decode(line)
  if not msg then
    send({ id = nil, ok = false, error = "bad JSON: " .. tostring(jerr) })
    return
  end
  dispatch(msg)
end

local function process_buffer()
  while true do
    local nl = string.find(state.buf, "\n", 1, true)
    if not nl then break end
    local line = string.sub(state.buf, 1, nl - 1)
    state.buf = string.sub(state.buf, nl + 1)
    if line ~= "" then handle_line(line) end
  end
end

local function poll_accept(server)
  if not server or not server.accept then return end
  local ok, conn = pcall(server.accept, server)
  if not ok or not conn then return end
  if state.conn then
    log("replacing previous client")
    drop_conn()
  end
  if conn.settimeout then pcall(conn.settimeout, conn, 0) end
  state.conn = conn
  state.buf = ""
  log("client connected")
  -- Replay the last rom_loaded so a late-connecting backend still learns the
  -- current ROM without polling get_rom_info.
  if state.last_rom_event then send(state.last_rom_event) end
end

local function poll_client()
  if not state.conn then return end
  local ok, data, err = pcall(state.conn.receive, state.conn)
  if not ok then
    log("receive error: %s", tostring(data))
    drop_conn()
  elseif data then
    state.buf = state.buf .. data
    process_buffer()
  elseif err == "closed" then
    log("client closed")
    drop_conn()
  end
  -- else: timeout / no data — stay non-blocking.
end

local function check_rom_loaded()
  local hash = try(gameinfo and gameinfo.getromhash)
  if hash == nil or hash == "" then return end
  if hash == state.last_hash then return end
  state.last_hash = hash
  state.watches = nil -- addresses from the previous ROM are stale
  local info = rom_info()
  local event = {
    event = "rom_loaded",
    name = info.name,
    hash = info.hash,
    system = info.system,
    width = info.width,
    height = info.height,
    domains = info.domains,
  }
  state.last_rom_event = event
  send(event)
  log("rom_loaded: %s (%s)", info.name, info.hash)
end

-- ===========================================================================
-- Memory watches (Task 2.1)
-- ===========================================================================
-- Polled from both transports' frame loops. Every `watch_interval` frames,
-- each watch range is re-read; a `memory_changed` event fires only once the
-- bytes have stayed identical for `watch_stabilize` consecutive checks
-- (prevents spamming mid-typewriter, per docs/02-bizhawk-bridge.md).
local function poll_watches()
  local ws = state.watches
  if not ws or #ws == 0 then return end
  local frame = try(emu and emu.framecount) or 0
  if frame < state.watch_next_frame then return end
  state.watch_next_frame = frame + state.watch_interval
  for _, w in ipairs(ws) do
    local okr, cur = pcall(read_range, w.domain, w.addr, w.length)
    if okr then
      if cur == w.last then
        w.pending = nil
        w.pending_count = 0
      else
        if w.pending == cur then
          w.pending_count = w.pending_count + 1
        else
          w.pending = cur
          w.pending_count = 1
        end
        if w.pending_count >= state.watch_stabilize then
          emit_event({
            event = "memory_changed",
            watch_id = w.id,
            frame = frame,
            bytes_b64 = base64_encode(cur),
          })
          w.last = cur
          w.pending = nil
          w.pending_count = 0
        end
      end
    end
  end
end

-- ===========================================================================
-- Main loop
-- ===========================================================================
-- ===========================================================================
-- Transport 2: BizHawk built-in comm.socketServer* (client -> Python server)
-- ===========================================================================
-- BizHawk launched with: EmuHawk.exe --socket_ip=127.0.0.1 --socket_port=8766
-- On each frame, Lua sends one queued outbound message (event/response/poll)
-- via comm.socketServerSend() and reads one inbound message from Python via
-- comm.socketServerResponse(). Python replies with {"cmd":"noop"} when idle,
-- or a JSON request {"id":N,"cmd":"..."}.
local function step_frame()
  if client and client.ispaused and try(client.ispaused) and emu and emu.yield then
    emu.yield()
  else
    emu.frameadvance()
  end
end

local function run_comm_client_loop()
  if comm.socketServerSetTimeout then
    pcall(comm.socketServerSetTimeout, 5) -- 5ms max wait so game stays 60fps
  end
  if comm.socketServerIsConnected and not comm.socketServerIsConnected() then
    log("waiting for Python server at 127.0.0.1:%d ...", PORT)
  else
    log("using BizHawk built-in comm.socketServer* (127.0.0.1:%d)", PORT)
  end

  local outbox = {}
  local last_hash = nil
  emit_event = function(ev) outbox[#outbox + 1] = ev end

  local function queue_rom_loaded()
    local hash = try(gameinfo and gameinfo.getromhash)
    if hash == nil or hash == "" or hash == last_hash then return end
    last_hash = hash
    state.watches = nil -- addresses from the previous ROM are stale
    local info = rom_info()
    outbox[#outbox + 1] = {
      event = "rom_loaded",
      name = info.name,
      hash = info.hash,
      system = info.system,
      width = info.width,
      height = info.height,
      domains = info.domains,
    }
    log("rom_loaded: %s (%s)", info.name, info.hash)
  end

  local function handle_inbound(raw)
    if type(raw) ~= "string" or raw == "" then return end
    local msg, jerr = JSON.decode(raw)
    if not msg then
      outbox[#outbox + 1] = { id = nil, ok = false, error = "bad JSON: " .. tostring(jerr) }
      return
    end
    if type(msg) ~= "table" or msg.cmd == "noop" then return end
    local id = msg.id
    local cmd = msg.cmd
    if type(cmd) ~= "string" then
      outbox[#outbox + 1] = { id = id, ok = false, error = "missing or invalid 'cmd'" }
      return
    end
    local handler = handlers[cmd]
    if not handler then
      outbox[#outbox + 1] = { id = id, ok = false, error = "Unknown command: " .. cmd }
      return
    end
    local ok, res, err = pcall(handler, msg)
    if not ok then
      outbox[#outbox + 1] = { id = id, ok = false, error = tostring(res) }
    elseif res == true then
      outbox[#outbox + 1] = { id = id, ok = true, data = err }
    else
      outbox[#outbox + 1] = { id = id, ok = false, error = tostring(err) }
    end
  end

  while not RT.stop do
    local ok, lerr = pcall(function()
      queue_rom_loaded()
      poll_watches()
      local payload = table.remove(outbox, 1) or { event = "poll" }
      local sok, sent = pcall(comm.socketServerSend, JSON.encode(payload))
      if sok and sent and sent >= 0 then
        local rok, reply = pcall(comm.socketServerResponse)
        if rok and type(reply) == "string" and reply ~= "" then
          handle_inbound(reply)
        end
      end
    end)
    if not ok then
      log("comm loop error: %s", tostring(lerr))
    end
    step_frame()
  end
  log("bridge stopped")
end

local function main()
  local has_socket, socket = pcall(require, "socket")
  if has_socket and socket and socket.bind then
    local server, berr = socket.bind("127.0.0.1", PORT)
    if server then
      if server.settimeout then pcall(server.settimeout, server, 0) end
      log("listening on 127.0.0.1:%d (LuaSocket JSON-Lines)", PORT)
      emit_event = send

      while not RT.stop do
        local ok, lerr = pcall(function()
          poll_accept(server)
          poll_client()
          check_rom_loaded()
          poll_watches()
        end)
        if not ok then
          log("loop error: %s", tostring(lerr))
        end
        step_frame()
      end

      drop_conn()
      pcall(server.close, server)
      log("bridge stopped")
      return
    end
    -- Port already taken (normally: the Python backend is listening there,
    -- per docs/02-bizhawk-bridge.md). Fall back to the built-in client mode
    -- instead of dying.
    log("socket.bind failed (%s); falling back to comm.socketServer*", tostring(berr))
  end

  if comm and comm.socketServerSend and comm.socketServerResponse then
    run_comm_client_loop()
    return
  end

  log("FATAL: Neither LuaSocket ('socket') nor comm.socketServerSend is available.")
end

-- ===========================================================================
-- Test hooks (backend/tests/test_bizhawk_lua.py drives the bridge via lupa)
-- ===========================================================================
RT._test = {
  handlers = handlers,
  JSON = JSON,
  base64_encode = base64_encode,
  state = state,
  poll_watches = poll_watches,
}

main()
