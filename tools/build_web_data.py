#!/usr/bin/env python3
"""Compile the map's data into the compact files that pedestrian-map.html loads.

Inputs
  data/city.json            OSM ways from Overpass (`out geom`), the same file the page used to load directly
  Terrarium elevation tiles  fetched once from AWS Open Data and kept in data/cache/dem/
  Wiener Linien GTFS         fetched once and kept in data/cache/gtfs_wienerlinien.zip (or pass --gtfs)
  New paths                  official (GIP) paths missing from OSM and the ones our models found, read from the `model`
                             branch on GitHub (data_for_app_from_model/), which is fetched on every run

Outputs (data/web/)
  bin/walk.<hash>.bin.gz  walkable network: nodes, ways, display categories and tags, per-node elevation
  bin/boundary.<hash>.geojson  Vienna's city limits (OSM relation 109166, via Nominatim), drawn on the map at all times
  bin/transit.<hash>.bin.gz  stops, lines, trip patterns, a typical weekday / Saturday / Sunday timetable, transfers, shapes
  bin/newpaths.<hash>.bin.gz  the new paths and how they join the walk network (see build_new_paths)
  manifest.json           which files are current; the page fetches it first, then the hashed files (cached for good,
                          which is why they sit in their own folder: the host can mark bin/ immutable without the manifest)

Both .bin files share one container format, read by `unpack()` in the page:
  "CPW1" | u32 header length | header JSON | padding to 8 | sections (little-endian arrays, each padded to 8)
The header's "sections" entry maps a name to {dtype, offset, length}, offset counted from the end of the padding.

Usage
  python tools/build_web_data.py                        # build data/web/
  python tools/build_web_data.py --new-paths-only       # only refresh the new paths; keeps the walk and transit files
  python tools/build_web_data.py --urbanblogs ~/urban_blogs/UrbanBlogs
      also copy the page, Leaflet and data/web into <UrbanBlogs>/posts/vienna/, ready to commit and push (Netlify deploys it)
"""
import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / 'data' / 'cache'
OUT = ROOT / 'data' / 'web'
GTFS_URL = 'https://www.wienerlinien.at/ogd_realtime/doku/ogd/gtfs/gtfs.zip'
# S-Bahn and regional rail: Mobilitätsverbünde Österreich's "Austrian rail (ÖBB and other rail operators)" GTFS, fetched
# through Transitland's API (which mirrors it, licence: redistribution and derived products allowed, with attribution).
# Needs a Transitland API key in the TRANSITLAND_API_KEY environment variable; without one the build skips rail.
TRANSITLAND_API = 'https://transit.land/api/v2/rest'
RAIL_FEED = 'f-oebb~at'
# Both credits are required: the feed's licence names Mobilitätsverbünde Österreich, and Transitland's terms (accepted by
# downloading through its API) ask for attribution to Transitland too. The page shows both in the map's credits.
RAIL_ATTRIBUTION = 'Data source: Mobilitätsverbünde Österreich OG - data.mobilitaetsverbuende.at, via Transitland (transit.land)'
# Train categories kept (by the prefix of the line name): S-Bahn and regional trains. Long-distance trains (RJ, RJX,
# IC, EC, NJ, WESTbahn...) are left out, since they need other tickets. Only stops inside the city limits are used.
RAIL_CATEGORIES = ('S', 'R', 'REX', 'CJX')
# Plus ÖBB's rail replacement buses (Schienenersatzverkehr, lines SV...), which run while a stretch is closed: in the
# 2026 feed, for instance, they replace the S-Bahn trunk line through Wien Mitte and Rennweg.
RAIL_REPLACEMENT = 'SV'
RAIL_COLORS = {'S': '0067B1', 'R': '7B3F99', 'REX': '7B3F99', 'CJX': '7B3F99', 'SV': 'E07B00'}
DEM_URL = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'
DEM_Z = 13
UA = {'User-Agent': 'CapstonePath-build/1.0'}
# Vienna's administrative boundary, simplified to about 5 m (polygon_threshold is in degrees)
BOUNDARY_URL = ('https://nominatim.openstreetmap.org/lookup?osm_ids=R109166&format=geojson'
                '&polygon_geojson=1&polygon_threshold=0.00005')

# ---- must match the page's rules (section 2 and 5 of pedestrian-map.html) ----
PED = {'footway', 'pedestrian', 'path', 'steps'}
NOT_WALKABLE = {'motorway', 'motorway_link', 'trunk', 'trunk_link', 'bridleway', 'proposed', 'construction',
                'raceway', 'bus_guideway', 'escape'}
CATS = ['', 'footway', 'pedestrian', 'path', 'steps', 'crossing', 'sidewalk']  # 0 = not drawn in the overview
TAG_KEYS = ['name', 'highway', 'surface', 'width', 'incline', 'lit', 'wheelchair']
F_STEPFREE_BLOCKED, F_BRIDGE_TUNNEL = 1, 2
F_OFFICIAL, F_MODEL = 4, 8   # new paths: usable only when the page's toggle for that source is on
F_NEW = F_OFFICIAL | F_MODEL

# New paths, from the `model` branch. The official ones come from GIP, Austria's official transport network.
NEW_REMOTE, NEW_BRANCH, NEW_DIR = 'origin', 'model', 'data_for_app_from_model'
GIP_SOURCE = 'GIP Österreich (gip.gv.at), OGD release 26.04, CC BY 4.0'
MODELS = (3, 2, 1)           # newest first: a gap several models found is drawn as the newest one found it
MATCH_M, MATCH_DEG = 8, 35   # a path follows another if within 8 m and 35 degrees of it (the model branch's matching rule)
COVERED = 0.8                # ...along at least this share of its length
JOIN_GIP_M = 15              # joins to OSM where GIP says the path meets one OSM already has
JOIN_END_M = 3               # any other end of an official path is a dead end, unless it all but touches an OSM way
JOIN_MODEL_M = 8             # ends of the model's routes

MAX_TRANSFER_M = 400   # footpaths between stops are precomputed up to this walking distance
MAX_SNAP_M = 300       # a stop further than this from the walk network can't be reached on foot
SHAPE_TOLERANCE_M = 3  # Douglas-Peucker tolerance for transit line shapes
# Step-free access to U-Bahn platforms. Wiener Linien states that all 109 U-Bahn station buildings have lifts
# (https://www.wienerlinien.at/barrierefreiheit), but OSM doesn't always connect a platform's footways to its lift.
# For step-free routing, such a platform gets an assumed lift link to the nearest point of the step-free network.
LIFT_LINK_MAX_M = 150  # look this far (horizontally) for the station's step-free network
LIFT_PENALTY_S = 90    # waiting for and riding the lift
WALK_SPEED = 1.39      # m/s, as in the page
GAPS_CSV = ROOT / 'data' / 'step_free_gaps.csv'  # U-Bahn platforms OSM doesn't connect step-free: an OSM review list


def is_ped(t): return t.get('highway') in PED
def is_walkable(t):
    h = t.get('highway')
    return bool(h) and h not in NOT_WALKABLE and t.get('foot') != 'no' and t.get('access') != 'private'


def category(t):
    if not is_ped(t): return 0
    h = t['highway']
    if h == 'footway':
        return CATS.index({'sidewalk': 'sidewalk', 'crossing': 'crossing'}.get(t.get('footway'), 'footway'))
    return CATS.index(h)


def haversine(lat1, lon1, lat2, lon2):
    r = math.pi / 180
    h = np.sin((lat2 - lat1) * r / 2) ** 2 + np.cos(lat1 * r) * np.cos(lat2 * r) * np.sin((lon2 - lon1) * r / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(h))


class Strings:
    def __init__(self): self.list, self.idx = [''], {'': 0}
    def __call__(self, s):
        s = s or ''
        if s not in self.idx: self.idx[s] = len(self.list); self.list.append(s)
        return self.idx[s]


def pack(header, arrays):
    """Container format described in the module docstring."""
    sections, chunks, off = {}, [], 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        assert a.dtype.byteorder in '<|=' and a.dtype.str[1:] in ('u1', 'i2', 'u2', 'i4', 'u4', 'f4', 'f8'), (name, a.dtype)
        b = a.tobytes()
        sections[name] = {'dtype': a.dtype.str[1:], 'offset': off, 'length': int(a.size)}
        chunks.append(b + b'\0' * (-len(b) % 8))
        off += len(chunks[-1])
    hj = json.dumps({**header, 'sections': sections}, separators=(',', ':'), ensure_ascii=False).encode()
    head = b'CPW1' + len(hj).to_bytes(4, 'little') + hj
    return head + b'\0' * (-len(head) % 8) + b''.join(chunks)


def unpack(blob):
    """The reverse of pack(): (header, arrays)."""
    assert blob[:4] == b'CPW1'
    n = int.from_bytes(blob[4:8], 'little')
    header, base = json.loads(blob[8:8 + n]), -(-(8 + n) // 8) * 8
    return header, {k: np.frombuffer(blob, '<' + v['dtype'], v['length'], base + v['offset'])
                    for k, v in header.pop('sections').items()}


def fetch(url, dest, headers=None):
    """Download url to dest once (later calls reuse the file)."""
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print('  downloading', url)
        with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **(headers or {})}), timeout=600) as r, \
                open(str(dest) + '.part', 'wb') as f:
            shutil.copyfileobj(r, f)
        Path(str(dest) + '.part').rename(dest)
    return dest


def fetch_latest(url, dest):
    """Download url to dest only if the server has a newer copy than the cached one (conditional GET on the
    ETag / Last-Modified it sent last time). Falls back to the cached copy when offline."""
    meta_path = Path(str(dest) + '.meta.json')
    meta = json.loads(meta_path.read_text()) if meta_path.exists() and dest.exists() else {}
    cond = {k: v for k, v in (('If-None-Match', meta.get('etag')), ('If-Modified-Since', meta.get('last_modified'))) if v}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **cond}), timeout=600) as r, \
                open(str(dest) + '.part', 'wb') as f:
            print('  downloading', url)
            shutil.copyfileobj(r, f)
            meta = {'etag': r.headers.get('ETag'), 'last_modified': r.headers.get('Last-Modified'),
                    'fetched_at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}
        Path(str(dest) + '.part').rename(dest)
        meta_path.write_text(json.dumps(meta, indent=1))
    except urllib.error.HTTPError as e:
        if e.code != 304: raise
        print(f'  {dest.name}: up to date (server copy unchanged since {meta.get("last_modified") or meta.get("fetched_at")})')
    except urllib.error.URLError as e:
        if not dest.exists(): raise
        print(f'  {dest.name}: could not check for a newer version ({e.reason}); using the cached copy')
    return dest


def transitland(path, key):
    req = urllib.request.Request(f'{TRANSITLAND_API}/{path}', headers={**UA, 'apikey': key})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def fetch_rail_gtfs():
    """The newest version of the rail feed, from Transitland. Asks every run which version is current, downloads
    it only if it isn't cached yet (checking the file against the version's SHA-1), and removes older copies.
    Returns (zip path, info) or (None, reason) when it can't (no API key, or offline with nothing cached)."""
    key = os.environ.get('TRANSITLAND_API_KEY', '').strip()
    cached = sorted(CACHE.glob(f'gtfs_{RAIL_FEED}_*.zip'), key=lambda p: p.stat().st_mtime)
    if not key:
        return (cached[-1], {'note': 'TRANSITLAND_API_KEY not set; using the cached version'}) if cached else \
               (None, 'TRANSITLAND_API_KEY is not set, so S-Bahn and regional rail are left out')
    try:
        feed = transitland(f'feeds/{RAIL_FEED}', key)['feeds'][0]
    except (urllib.error.URLError, KeyError, IndexError) as e:
        if cached: return cached[-1], {'note': f'could not check Transitland ({e}); using the cached version'}
        return None, f'could not reach Transitland ({e})'
    lic = feed.get('license') or {}
    if lic.get('redistribution_allowed') == 'no' or lic.get('create_derived_product') == 'no':
        return None, f'the rail feed\'s licence no longer allows redistribution or derived products ({lic.get("url")})'
    v = feed['feed_versions'][0]
    dest = CACHE / f'gtfs_{RAIL_FEED}_{v["sha1"]}.zip'
    if dest.exists():
        print(f'  rail feed: up to date (version {v["sha1"][:10]}, fetched by Transitland {v["fetched_at"][:10]})')
    else:
        print(f'  rail feed: new version {v["sha1"][:10]} ({v.get("earliest_calendar_date")} to {v.get("latest_calendar_date")})')
        fetch(f'{TRANSITLAND_API}/feed_versions/{v["sha1"]}/download', dest, headers={'apikey': key})
        got = hashlib.sha1(dest.read_bytes()).hexdigest()
        if got != v['sha1']:
            dest.unlink()
            raise SystemExit(f'rail feed download is corrupt (SHA-1 {got}, expected {v["sha1"]})')
    for old in cached:
        if old != dest: old.unlink()
    return dest, {'name': feed.get('name'), 'version': v['sha1'], 'from': v.get('earliest_calendar_date'),
                  'to': v.get('latest_calendar_date'), 'license': lic.get('url'), 'attribution': RAIL_ATTRIBUTION}


# ============================== walk network ==============================

def dem_elevations(lat, lon):
    """Ground elevation (m) at each point, bilinear on Terrarium z13 tiles (NaN where a tile is missing)."""
    n = 2 ** DEM_Z
    x = (lon + 180) / 360 * n
    y = (1 - np.log(np.tan(np.radians(lat)) + 1 / np.cos(np.radians(lat))) / math.pi) / 2 * n
    out = np.full(lat.shape, np.nan)
    px, py = x * 256 - 0.5, y * 256 - 0.5  # pixel centres
    x0, y0 = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    fx, fy = px - x0, py - y0
    tiles = {}

    def tile(tx, ty):
        if (tx, ty) not in tiles:
            p = fetch(DEM_URL.format(z=DEM_Z, x=tx, y=ty), CACHE / 'dem' / str(DEM_Z) / str(tx) / f'{ty}.png')
            rgb = np.asarray(Image.open(p).convert('RGB'), dtype=np.float64)
            tiles[(tx, ty)] = rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768
        return tiles[(tx, ty)]

    def sample(gx, gy):  # global pixel coords -> elevation
        tx, ty = gx // 256, gy // 256
        v = np.empty(gx.shape)
        for key in set(zip(tx.tolist(), ty.tolist())):
            m = (tx == key[0]) & (ty == key[1])
            v[m] = tile(*key)[gy[m] - key[1] * 256, gx[m] - key[0] * 256]
        return v

    out = (sample(x0, y0) * (1 - fx) * (1 - fy) + sample(x0 + 1, y0) * fx * (1 - fy)
           + sample(x0, y0 + 1) * (1 - fx) * fy + sample(x0 + 1, y0 + 1) * fx * fy)
    print(f'  elevation from {len(tiles)} DEM tiles: {np.nanmin(out):.0f}–{np.nanmax(out):.0f} m')
    return out


def build_walk(city_path):
    print('Walk network from', city_path)
    d = json.load(open(city_path))
    ways = [e for e in d['elements'] if e.get('type') == 'way' and e.get('geometry') and e.get('nodes')]
    ways = [w for w in ways if is_ped(w.get('tags', {})) or is_walkable(w.get('tags', {}))]

    node_idx, lat, lon = {}, [], []
    off, wnodes, cat, flags, ids, tags = [0], [], [], [], [], []
    S = Strings()
    for w in ways:
        t = w.get('tags', {})
        for nid, p in zip(w['nodes'], w['geometry']):
            if p is None: continue  # never happens in a full `out geom`, but Overpass can clip
            if nid not in node_idx:
                node_idx[nid] = len(lat); lat.append(p['lat']); lon.append(p['lon'])
            wnodes.append(node_idx[nid])
        off.append(len(wnodes))
        c = category(t)
        cat.append(c)
        f = 0
        if (t.get('highway') == 'steps' and t.get('ramp:wheelchair') != 'yes') or t.get('wheelchair') == 'no':
            f |= F_STEPFREE_BLOCKED
        if t.get('bridge', 'no') != 'no' or t.get('tunnel', 'no') != 'no':
            f |= F_BRIDGE_TUNNEL
        flags.append(f)
        ids.append(w['id'])
        tags.append([S(t.get(k)) if c else 0 for k in TAG_KEYS])  # popups are only shown for drawn ways
    lat, lon = np.array(lat), np.array(lon)
    off, wnodes = np.array(off, np.uint32), np.array(wnodes, np.uint32)
    flags = np.array(flags, np.uint8)
    assert max(ids) < 2 ** 32

    # Elevation per way-node, so bridges and tunnels can use their own profile (ground elevation is wrong there):
    # interpolate between the way's two ends by distance, as the page used to do at runtime.
    node_ele = dem_elevations(lat, lon)
    ele = node_ele[wnodes]
    for wi in np.nonzero(flags & F_BRIDGE_TUNNEL)[0]:
        a, b = off[wi], off[wi + 1]
        if b - a < 2 or np.isnan(ele[a]) or np.isnan(ele[b - 1]): continue
        seg = haversine(lat[wnodes[a:b - 1]], lon[wnodes[a:b - 1]], lat[wnodes[a + 1:b]], lon[wnodes[a + 1:b]])
        cum = np.concatenate([[0], np.cumsum(seg)])
        ele[a:b] = ele[a] + (ele[b - 1] - ele[a]) * cum / (cum[-1] or 1)
    ele_dm = np.where(np.isnan(ele), -32768, np.round(ele * 10)).astype(np.int16)

    walk = dict(lat=lat, lon=lon, off=off, wnodes=wnodes, flags=flags, way_ids=ids, node_ids=list(node_idx),
                way_tags=[w.get('tags', {}) for w in ways])
    header = {
        'kind': 'walk', 'format': 1, 'cats': CATS, 'tagKeys': TAG_KEYS, 'strings': S.list,
        'osm_timestamp': d.get('osm3s', {}).get('timestamp_osm_base'),
        'counts': {'nodes': len(lat), 'ways': len(ways), 'wayNodes': int(len(wnodes))},
        'bbox': [float(lat.min()), float(lon.min()), float(lat.max()), float(lon.max())],
    }
    arrays = {
        'nodeLat': np.round(lat * 1e7).astype(np.int32), 'nodeLon': np.round(lon * 1e7).astype(np.int32),
        'wayOff': off, 'wayNodes': wnodes, 'wayEle': ele_dm,
        'wayCat': np.array(cat, np.uint8), 'wayFlags': flags, 'wayId': np.array(ids, np.uint32),
        'wayTags': np.array(tags, np.uint32).ravel(),
    }
    print(f'  {len(ways):,} ways, {len(lat):,} nodes')
    return header, arrays, walk


def walk_matrix(walk, step_free, new=0):
    """Undirected walking graph in metres, as a scipy CSR matrix. `new`: which new paths to include (F_OFFICIAL | F_MODEL)."""
    off, wn = walk['off'], walk['wnodes']
    keep = np.ones(len(wn), bool)
    keep[off[:-1]] = False                      # an edge ends at every way-node except a way's first
    wi = np.repeat(np.arange(len(off) - 1), np.diff(off))
    fl = walk['flags'][wi]
    if step_free: keep &= (fl & F_STEPFREE_BLOCKED) == 0
    keep &= ((fl & F_NEW) == 0) | ((fl & new) != 0)
    b = wn[keep]; a = wn[np.nonzero(keep)[0] - 1]
    d = haversine(walk['lat'][a], walk['lon'][a], walk['lat'][b], walk['lon'][b])
    d = np.maximum(d, 0.01)                     # scipy treats explicit zeros as missing edges
    n = len(walk['lat'])
    # Two ways can share an edge; keep the shorter, since tocsr() would add their lengths up.
    order = np.lexsort((d, np.maximum(a, b), np.minimum(a, b)))
    a, b, d = np.minimum(a, b)[order], np.maximum(a, b)[order], d[order]
    first = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])] & (a != b)
    a, b, d = a[first], b[first], d[first]
    return coo_matrix((np.concatenate([d, d]), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n, n)).tocsr()


# ============================== transit ==============================

def read_csv(z, name):
    with z.open(name) as f:
        yield from csv.DictReader(io.TextIOWrapper(f, encoding='utf-8-sig'))


def secs(hms):
    h, m, s = hms.split(':')
    return int(h) * 3600 + int(m) * 60 + int(s)


def austrian_holidays(year):
    """Austria's 13 federal public holidays, as {date: name}; Wiener Linien runs its Sunday timetable on all of them.
    Keep in step with austrianHolidays() in pedestrian-map.html, which also shows the names."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    easter = dt.date(year, (h + l - 7 * m + 114) // 31, (h + l - 7 * m + 114) % 31 + 1)
    days = {dt.date(year, 1, 1): 'Neujahr', dt.date(year, 1, 6): 'Heilige Drei Könige', dt.date(year, 5, 1): 'Staatsfeiertag',
            dt.date(year, 8, 15): 'Mariä Himmelfahrt', dt.date(year, 10, 26): 'Nationalfeiertag', dt.date(year, 11, 1): 'Allerheiligen',
            dt.date(year, 12, 8): 'Mariä Empfängnis', dt.date(year, 12, 25): 'Christtag', dt.date(year, 12, 26): 'Stefanitag'}
    for k, name in ((1, 'Ostermontag'), (39, 'Christi Himmelfahrt'), (50, 'Pfingstmontag'), (60, 'Fronleichnam')):
        days[easter + dt.timedelta(days=k)] = name
    return days


def day_type(day):
    if day.weekday() == 6 or day in austrian_holidays(day.year): return 'sunday'
    return 'saturday' if day.weekday() == 5 else 'weekday'


def rdp(xy, tol, force=()):
    """Douglas-Peucker; returns the indices of the points to keep. Points in `force` are always kept."""
    keep = np.zeros(len(xy), bool); keep[[0, -1]] = True; keep[list(force)] = True
    fixed = np.nonzero(keep)[0]
    stack = list(zip(fixed[:-1], fixed[1:]))
    while stack:
        i, j = stack.pop()
        if j <= i + 1: continue
        p, q = xy[i], xy[j]
        seg = q - p; L = np.hypot(*seg)
        pts = xy[i + 1:j]
        dist = np.abs(seg[0] * (pts[:, 1] - p[1]) - seg[1] * (pts[:, 0] - p[0])) / L if L > 0 else np.hypot(*(pts - p).T)
        k = int(np.argmax(dist))
        if dist[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return np.nonzero(keep)[0]


def write_gaps(gaps, used, slat, slon, stn_names, stop_station, S, stop_node, stop_node_sf, stop_lines, walk, lab_sf, main_sf):
    """OSM review list: U-Bahn platforms whose footways reach the rest of the network only by stairs or escalators.
    Each row names the cut-off piece of network the platform snapped to and the nearest same-level footway that does
    reach the street step-free, i.e. where a connection (often to a lift landing) is probably missing in OSM."""
    lab_main = lab_sf[main_sf[0]]
    flat_level = collections.defaultdict(set)  # node -> levels of the flat (non-stairs) ways through it
    for w, t in enumerate(walk['way_tags']):
        L = t.get('level')
        if L and ';' not in L and t.get('highway') != 'steps':
            for n in walk['wnodes'][walk['off'][w]:walk['off'][w + 1]]: flat_level[int(n)].add(L)
    node_ways = collections.defaultdict(set)
    for w in range(len(walk['way_ids'])):
        for n in walk['wnodes'][walk['off'][w]:walk['off'][w + 1]]: node_ways[int(n)].add(w)
    k0 = math.cos(math.radians(48.2))
    mlat, mlon = walk['lat'][main_sf], walk['lon'][main_sf]
    rows = []
    for i, link_m in gaps:
        n = stop_node[i]
        frag = np.nonzero(lab_sf == lab_sf[n])[0]
        frag_ways = sorted({walk['way_ids'][w] for c in frag for w in node_ways[int(c)]})
        levels = sorted(set().union(*(flat_level[int(c)] for c in frag)))
        best = (np.inf, None)
        for c in frag:  # nearest step-free-connected node on one of the fragment's levels
            d = np.hypot((mlat - walk['lat'][c]) * 111320, (mlon - walk['lon'][c]) * 111320 * k0)
            for k in np.nonzero(d < 60)[0]:
                if flat_level[int(main_sf[k])] & set(levels) and d[k] < best[0]: best = (d[k], int(main_sf[k]))
        rows.append({
            'station': S.list[stn_names[stop_station[i]]], 'gtfs_stop_id': used[i], 'lines': ' '.join(sorted(stop_lines[i])),
            'lat': f'{slat[i]:.6f}', 'lon': f'{slon[i]:.6f}', 'platform_levels': ' '.join(levels),
            'cut_off_nodes': len(frag), 'cut_off_way_ids': ' '.join(map(str, frag_ways)),
            'nearest_same_level_connected_m': '' if best[1] is None else round(best[0], 1),
            'nearest_same_level_connected_node': '' if best[1] is None else walk['node_ids'][best[1]],
            'assumed_lift_link_m': '' if link_m is None else round(link_m, 1),
            'osm_map': f'https://www.openstreetmap.org/#map=20/{slat[i]:.6f}/{slon[i]:.6f}',
            'josm_load': ('http://127.0.0.1:8111/load_object?objects=' + ','.join(f'w{w}' for w in frag_ways[:50])),
        })
    rows.sort(key=lambda r: (r['station'], r['gtfs_stop_id']))
    with open(GAPS_CSV, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['station'])
        wr.writeheader(); wr.writerows(rows)


def in_polygon(lon, lat, geom):
    """Even-odd point-in-polygon test of many points against a GeoJSON (Multi)Polygon, holes included."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    inside = np.zeros(len(lon), bool)
    for poly in ([geom['coordinates']] if geom['type'] == 'Polygon' else geom['coordinates']):
        for ring in poly:
            r = np.asarray(ring, float)
            for (x1, y1), (x2, y2) in zip(r[:-1], r[1:]):
                c = np.nonzero((y1 > lat) != (y2 > lat))[0]
                if len(c):
                    xc = x1 + (lat[c] - y1) * (x2 - x1) / (y2 - y1)
                    inside[c[lon[c] < xc]] ^= True
    return inside


def reference_days(z, prefer=None):
    """A representative date and its running services for each day type: the most common set of running services among
    that type's dates (so a one-off holiday or construction week doesn't get picked), latest date on ties. With prefer
    (day type -> date, from the main feed), that date is used when this feed runs on it, so all feeds describe one day."""
    cal = {r['service_id']: r for r in read_csv(z, 'calendar.txt')}
    exc = collections.defaultdict(dict)
    for r in read_csv(z, 'calendar_dates.txt'): exc[r['service_id']][r['date']] = r['exception_type']
    days = sorted({d for r in cal.values() for d in (r['start_date'], r['end_date'])} | {d for e in exc.values() for d in e})
    first, last = (dt.datetime.strptime(days[0], '%Y%m%d').date(), dt.datetime.strptime(days[-1], '%Y%m%d').date())
    wdname = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']

    def active(day):
        ds = day.strftime('%Y%m%d')
        s = {sid for sid, r in cal.items() if r['start_date'] <= ds <= r['end_date'] and r[wdname[day.weekday()]] == '1'}
        for sid, e in exc.items():
            if ds in e: (s.add if e[ds] == '1' else s.discard)(sid)
        return frozenset(s)

    by_type = collections.defaultdict(list)
    day = first
    while day <= last:
        s = active(day)
        if s: by_type[day_type(day)].append((day, s))
        day += dt.timedelta(days=1)
    ref = {}
    for t in ('weekday', 'saturday', 'sunday'):
        same = [x for x in by_type[t] if prefer and x[0] == prefer.get(t)]
        if same:
            ref[t] = same[0]
            print(f'  {t}: {ref[t][0]} ({len(ref[t][1])} services, same date as the main feed)')
            continue
        counts = collections.Counter(s for _, s in by_type[t])
        best = max(counts.values())
        ref[t] = max((d, s) for d, s in by_type[t] if counts[s] == best)
        print(f'  {t}: {ref[t][0]} ({len(ref[t][1])} services, runs on {best} of {len(by_type[t])} {t} dates)')
    return ref, first, last


def read_stop_times(z, want):
    import pandas as pd
    parts = []
    with z.open('stop_times.txt') as f:
        for ch in pd.read_csv(f, usecols=['trip_id', 'arrival_time', 'departure_time', 'stop_id', 'stop_sequence', 'shape_dist_traveled'],
                              dtype={'trip_id': str, 'stop_id': str, 'arrival_time': str, 'departure_time': str}, chunksize=2_000_000):
            parts.append(ch[ch.trip_id.isin(want)])
    st = pd.concat(parts).sort_values(['trip_id', 'stop_sequence']).reset_index(drop=True)
    to_s = lambda col: (lambda p: p[0].astype(int) * 3600 + p[1].astype(int) * 60 + p[2].astype(int))(st[col].str.split(':', expand=True))
    st['arr'], st['dep'] = to_s('arrival_time'), to_s('departure_time')
    return st


def read_shapes(z, ids, prefix=''):
    import pandas as pd
    parts = []
    with z.open('shapes.txt') as f:
        for ch in pd.read_csv(f, dtype={'shape_id': str}, chunksize=4_000_000):
            parts.append(ch[ch.shape_id.isin(ids)])
    sh = pd.concat(parts)
    sh['shape_id'] = prefix + sh.shape_id
    return sh


def rail_step_free(z, stops, platforms):
    """Step-free access to rail platforms, from the feed's pathways (station walkways, stairs, escalators, lifts):
    platform -> [(lat, lon, seconds) of each station entrance reachable without stairs or escalators]; [] means there
    is no step-free way in. Platforms the pathways don't cover are left out (OpenStreetMap decides for those)."""
    if 'pathways.txt' not in z.namelist(): return {}
    pw = list(read_csv(z, 'pathways.txt'))
    ids = sorted({p[k] for p in pw for k in ('from_stop_id', 'to_stop_id')})
    ix = {sid: i for i, sid in enumerate(ids)}
    edge = {}
    for p in pw:
        if p['pathway_mode'] in ('2', '4'): continue          # stairs, escalator
        a, b, t = ix[p['from_stop_id']], ix[p['to_stop_id']], max(1.0, float(p['traversal_time'] or 60))
        for e in ([(a, b), (b, a)] if p['is_bidirectional'] == '1' else [(a, b)]): edge[e] = min(t, edge.get(e, t))
    G = coo_matrix((list(edge.values()), ([e[0] for e in edge], [e[1] for e in edge])), shape=(len(ids),) * 2).tocsr()
    ent = [i for i, sid in enumerate(ids) if stops.get(sid, {}).get('location_type') == '2']
    plat = sorted(sid for sid in platforms if sid in ix)
    if not plat or not ent: return {}
    D = dijkstra(G, indices=[ix[sid] for sid in plat])[:, ent]
    return {sid: [(float(stops[ids[ent[k]]]['stop_lat']), float(stops[ids[ent[k]]]['stop_lon']), float(row[k]))
                  for k in np.nonzero(np.isfinite(row))[0]] for sid, row in zip(plat, D)}


def load_rail(path, prefer, boundary, info):
    """S-Bahn and regional trains from the Austrian rail feed, cut down to their stops inside Vienna: each trip keeps
    its runs of two or more consecutive stops inside the city limits (a train that leaves and comes back becomes two
    trips). IDs get an 'R:' prefix so they can't clash with Wiener Linien's."""
    print('Rail from', path.name)
    z = zipfile.ZipFile(path)
    routes = {r['route_id']: r for r in read_csv(z, 'routes.txt')}
    # By the line name (S1, REX7, CJX5...; long-distance lines are A1, A12...): many S-Bahn trips have no train number.
    category = lambda rt: (re.match(r'[A-Za-z]+', rt['route_short_name'] or '') or [''])[0]
    trips = {r['trip_id']: r for r in read_csv(z, 'trips.txt')
             if (routes[r['route_id']]['route_type'], category(routes[r['route_id']])) in
             {('2', c) for c in RAIL_CATEGORIES} | {('3', RAIL_REPLACEMENT)}}
    ref, first, last = reference_days(z, prefer)
    want = {tid for tid, r in trips.items() if any(r['service_id'] in svc for _, svc in ref.values())}
    st = read_stop_times(z, want)
    stops = {r['stop_id']: r for r in read_csv(z, 'stops.txt')}
    ids = [sid for sid, r in stops.items() if r['stop_lat']]
    inside_ids = set(np.array(ids)[in_polygon([float(stops[x]['stop_lon']) for x in ids],
                                              [float(stops[x]['stop_lat']) for x in ids], boundary)])
    inside = st.stop_id.isin(inside_ids).to_numpy()
    tid = st.trip_id.to_numpy()
    run = np.cumsum(np.r_[True, (tid[1:] != tid[:-1]) | (inside[1:] != inside[:-1])])
    st = st.assign(run=run)[inside]
    st = st[st.groupby('run').run.transform('size') >= 2].copy()
    n_orig = st.trip_id.nunique()
    st['trip_id'] = 'R:' + st.trip_id + '~' + st.run.astype(str)
    st = st.drop(columns='run').reset_index(drop=True)
    P = lambda x: 'R:' + x if x else x
    out_trips = {}
    for t in st.trip_id.unique():
        r = trips[t[2:].rsplit('~', 1)[0]]
        out_trips[t] = {**r, 'route_id': P(r['route_id']), 'service_id': P(r['service_id']), 'shape_id': P(r['shape_id'])}
    used_agencies = {routes[r['route_id'][2:]]['agency_id'] for r in out_trips.values()}
    platforms = set(st.stop_id)
    sf = rail_step_free(z, stops, platforms)
    print(f'  {n_orig:,} trains stop at least twice in Vienna ({len(out_trips):,} trips after cutting at the city limits), '
          f'{len(platforms)} platforms; station data covers {sum(p in sf for p in platforms)}, '
          f'{sum(1 for p in platforms if sf.get(p))} of them step-free')
    return {
        'zip': z, 'stop_times': st, 'trips': out_trips, 'routes': {P(k): v for k, v in routes.items()},
        'ref': {t: (d, frozenset(P(x) for x in svc)) for t, (d, svc) in ref.items()},
        # Station names without the 'Wien ' prefix ÖBB uses, like Wiener Linien's ('Wien Penzing' -> 'Penzing').
        'stops': {sid: {**stops[sid], 'stop_name': re.sub(r'^Wien ', '', stops[sid]['stop_name'])} for sid in platforms},
        'step_free': sf,
        'agencies': [r['agency_name'] for r in read_csv(z, 'agency.txt') if r['agency_id'] in used_agencies],
        'feed': {**{k: v for k, v in (info or {}).items() if k != 'note'}, 'attribution': RAIL_ATTRIBUTION,
                 'from': first.isoformat(), 'to': last.isoformat(), 'categories': list(RAIL_CATEGORIES),
                 'dates': {t: d.isoformat() for t, (d, _) in ref.items()}},
    }


def footpaths(G, node_of, extra_m=None):
    """Walks of up to MAX_TRANSFER_M between stops: {(stop, stop): metres}. extra_m is added at each stop."""
    nodes = np.unique(node_of[node_of >= 0])
    at_node = collections.defaultdict(list)
    for i, n in enumerate(node_of):
        if n >= 0: at_node[n].append(i)
    out = {}
    for b in range(0, len(nodes), 32):
        D = dijkstra(G, directed=False, indices=nodes[b:b + 32], limit=MAX_TRANSFER_M)
        sub = D[:, nodes]
        for r, c in zip(*np.nonzero(np.isfinite(sub))):
            for i in at_node[nodes[b + r]]:
                for j in at_node[nodes[c]]:
                    if i != j: out[(i, j)] = sub[r, c] + (extra_m[i] + extra_m[j] if extra_m is not None else 0)
    return out


def build_transit(gtfs_path, walk, rail_path=None, rail_info=None, boundary=None):
    import pandas as pd
    print('Transit from', gtfs_path)
    z = zipfile.ZipFile(gtfs_path)
    agencies = [r['agency_name'] for r in read_csv(z, 'agency.txt')]
    routes = {r['route_id']: r for r in read_csv(z, 'routes.txt')}
    trips = {r['trip_id']: r for r in read_csv(z, 'trips.txt')}
    ref, first, last = reference_days(z)
    want = {tid for tid, r in trips.items() if any(r['service_id'] in s for _, s in ref.values())}
    st = read_stop_times(z, want)
    print(f'  {len(want):,} trips, {len(st):,} stop times on the reference days')
    stops_all = {r['stop_id']: r for r in read_csv(z, 'stops.txt')}
    wl_stops = set(stops_all)

    rail = load_rail(rail_path, {t: d for t, (d, _) in ref.items()}, boundary, rail_info) if rail_path else None
    if rail:
        routes.update(rail['routes']); trips.update(rail['trips'])
        for sid, r in rail['stops'].items(): stops_all.setdefault(sid, r)
        ref = {t: (d, svc | rail['ref'][t][1]) for t, (d, svc) in ref.items()}
        st = pd.concat([st, rail['stop_times']], ignore_index=True)
        agencies += rail['agencies']

    # ---- stops and stations (a station groups platforms by the first three parts of the DHID, e.g. at:49:1664) ----
    used = sorted(set(st.stop_id))
    sidx = {s: i for i, s in enumerate(used)}
    assert len(used) < 65535
    S = Strings()
    st_key = [':'.join(s.split(':')[:3]) for s in used]
    stations = sorted(set(st_key))
    stn_idx = {k: i for i, k in enumerate(stations)}
    slat = np.array([float(stops_all[s]['stop_lat']) for s in used]); slon = np.array([float(stops_all[s]['stop_lon']) for s in used])
    stop_station = np.array([stn_idx[k] for k in st_key], np.uint16)
    stn_names, stn_lat, stn_lon = [], [], []
    for k in stations:
        m = [i for i, kk in enumerate(st_key) if kk == k]
        named = [i for i in m if used[i] in wl_stops] or m   # Wiener Linien's name where the station has its platforms
        stn_names.append(S(collections.Counter(stops_all[used[i]]['stop_name'] for i in named).most_common(1)[0][0]))
        stn_lat.append(slat[m].mean()); stn_lon.append(slon[m].mean())

    # ---- snap stops to the main walk network ----
    A = walk_matrix(walk, False)
    ncomp, lab = connected_components(A, directed=False)
    main = np.nonzero(lab == np.bincount(lab).argmax())[0]
    k0 = math.cos(math.radians(48.2))
    proj = lambda la, lo: np.c_[la * 111320, lo * 111320 * k0]
    dist, nn = cKDTree(proj(walk['lat'][main], walk['lon'][main])).query(proj(slat, slon))
    stop_node = np.where(dist <= MAX_SNAP_M, main[nn], -1).astype(np.int32)
    print(f'  {len(used):,} stops in {len(stations):,} stations; {np.sum(stop_node < 0)} are more than {MAX_SNAP_M} m from the walk network')

    # ---- step-free: which stops OSM connects without stairs, and assumed lift links for U-Bahn platforms ----
    stop_types = collections.defaultdict(set)
    route_type = {tid: int(routes[trips[tid]['route_id']]['route_type']) for tid in set(st.trip_id)}
    for tid, sid in zip(st.trip_id.to_numpy(), st.stop_id.to_numpy()): stop_types[sidx[sid]].add(route_type[tid])
    stop_lines = collections.defaultdict(set)
    for tid, sid in zip(st.trip_id.to_numpy(), st.stop_id.to_numpy()): stop_lines[sidx[sid]].add(routes[trips[tid]['route_id']]['route_short_name'])
    G_sf = walk_matrix(walk, True)
    _, lab_sf = connected_components(G_sf, directed=False)
    main_sf = np.nonzero(lab_sf == np.bincount(lab_sf).argmax())[0]
    reach_sf = (stop_node >= 0) & (lab_sf[np.maximum(stop_node, 0)] == lab_sf[main_sf[0]])
    stop_node_sf = np.where(reach_sf, stop_node, -1).astype(np.int32)
    stop_lift_s = np.zeros(len(used), np.uint16)  # seconds of the assumed lift link (0 = none)
    ubahn = np.array([1 in stop_types[i] for i in range(len(used))])
    tree_sf = cKDTree(proj(walk['lat'][main_sf], walk['lon'][main_sf]))
    gaps = []
    for i in np.nonzero(ubahn & ~reach_sf & (stop_node >= 0))[0]:
        d, k = tree_sf.query(proj(slat[i:i + 1], slon[i:i + 1]))
        linked = d[0] <= LIFT_LINK_MAX_M
        if linked:
            stop_node_sf[i] = main_sf[k[0]]
            stop_lift_s[i] = round(d[0] / WALK_SPEED + LIFT_PENALTY_S)
        gaps.append((i, d[0] if linked else None))
    stop_sf_src = np.where(stop_lift_s > 0, 1, 0).astype(np.uint8)  # 1 = assumed U-Bahn lift link, 2 = rail station data
    # Rail platforms: the rail feed's station pathways say whether there is a step-free way in, and that beats OSM.
    rail_blocked, n_rail_link = set(), 0
    for i in np.nonzero([2 in stop_types[i] for i in range(len(used))])[0] if rail else []:
        ents = rail['step_free'].get(used[i])
        if ents is None: continue                      # not covered: OSM decides, as for trams and buses
        if not ents:                                   # only stairs or escalators
            stop_node_sf[i] = -1; rail_blocked.add(S.list[stn_names[stop_station[i]]]); continue
        if reach_sf[i]: continue                       # OSM's footways already reach the platform step-free
        best = None
        for la, lo, secs in ents:                      # else join the step-free network at the best entrance
            d, k = tree_sf.query(proj(np.array([la]), np.array([lo])))
            if d[0] <= LIFT_LINK_MAX_M and (best is None or secs + d[0] / WALK_SPEED < best[0]):
                best = (secs + d[0] / WALK_SPEED, main_sf[k[0]])
        if best:
            stop_node_sf[i], stop_lift_s[i], stop_sf_src[i] = best[1], round(best[0]), 2; n_rail_link += 1
        else:
            stop_node_sf[i] = -1
    if rail:
        print(f'  {sum(1 for t in rail["trips"].values() if rail["routes"][t["route_id"]]["route_type"] == "3"):,} of the rail trips '
              f'are replacement buses')
        print(f'  rail step-free: {n_rail_link} platforms joined through station entrances; no step-free access at '
              f'{", ".join(sorted(rail_blocked)) or "none"}')
    n_ub = int(ubahn.sum())
    print(f'  step-free in OSM: {n_ub - len(gaps)} of {n_ub} U-Bahn platforms; assumed lift links for '
          f'{sum(g[1] is not None for g in gaps)} (see {GAPS_CSV.relative_to(ROOT)})')
    write_gaps(gaps, used, slat, slon, stn_names, stop_station, S, stop_node, stop_node_sf, stop_lines, walk, lab_sf, main_sf)

    # ---- footpaths between stops, on the real walk network, with and without stairs ----
    fp = footpaths(A, stop_node)
    # Assumed lift links count as walking distance in the step-free transfers (the page divides by walking speed).
    fp_sf = footpaths(G_sf, stop_node_sf, stop_lift_s.astype(float) * WALK_SPEED)
    pairs = sorted(set(fp) | set(fp_sf))
    fp_off = np.zeros(len(used) + 1, np.uint32)
    for i, _ in pairs: fp_off[i + 1] += 1
    fp_off = np.cumsum(fp_off).astype(np.uint32)
    fp_to = np.array([j for _, j in pairs], np.uint16)
    fp_d = np.array([min(65534, round(fp[p])) if p in fp else 65535 for p in pairs], np.uint16)
    fp_dsf = np.array([min(65534, round(fp_sf[p])) if p in fp_sf else 65535 for p in pairs], np.uint16)
    print(f'  {len(pairs):,} transfer footpaths up to {MAX_TRANSFER_M} m ({int(np.sum(fp_dsf == 65535)):,} need stairs)')

    # ---- lines (a line = short name + type + colour; the feed repeats route_ids per timetable period) ----
    line_key, lines = {}, []
    def line_of(route_id):
        r = routes[route_id]
        typ = int(r['route_type'])
        cat = (re.match(r'[A-Za-z]+', r['route_short_name']) or [''])[0]
        replacement = route_id.startswith('R:') and typ == 3 and cat == RAIL_REPLACEMENT
        color = r.get('route_color') or (RAIL_COLORS.get(cat, '0067B1') if typ == 2 or replacement else
                                         {0: 'C00808', 1: '888888', 3: '0A295D'}.get(typ, '0A295D'))
        key = (r['route_short_name'], typ, color)
        if key not in line_key:
            line_key[key] = len(lines)
            lines.append({'name': r['route_short_name'], 'type': typ, 'color': '#' + color,
                          'text': '#' + (r.get('route_text_color') or 'FFFFFF'), **({'replacesRail': True} if replacement else {})})
        return line_key[key]

    # ---- trip patterns (same line, headsign, shape and stop list) and time profiles (offsets from first departure) ----
    pat_key, pats, prof_key, profs = {}, [], {}, []
    day_trips = {t: [] for t in ref}
    bounds = np.r_[0, np.nonzero(st.trip_id.to_numpy()[1:] != st.trip_id.to_numpy()[:-1])[0] + 1, len(st)]
    tid_col, stop_col = st.trip_id.to_numpy(), st.stop_id.to_numpy()
    arr_col, dep_col, sd_col = st.arr.to_numpy(), st.dep.to_numpy(), st.shape_dist_traveled.to_numpy()
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 2: continue
        tr = trips[tid_col[a]]
        stops_seq = tuple(sidx[s] for s in stop_col[a:b])
        key = (line_of(tr['route_id']), tr['trip_headsign'], tr['shape_id'] or None, stops_seq)
        if key not in pat_key:
            pat_key[key] = len(pats); pats.append((key, sd_col[a:b].astype(float)))  # each stop's distance along the shape
        t0 = int(dep_col[a])
        prof = tuple(int(x) - t0 for x in arr_col[a:b]) + tuple(int(x) - t0 for x in dep_col[a:b])
        if prof not in prof_key: prof_key[prof] = len(profs); profs.append(prof)
        for t, (_, svc) in ref.items():
            if tr['service_id'] in svc: day_trips[t].append((t0, pat_key[key], prof_key[prof]))

    # ---- shapes, with every stop's exact position inserted as a vertex ----
    # A ride is drawn as the shape between its two stops' vertices, so each stop needs a vertex exactly where it sits on
    # the shape: interpolated at its shape_dist_traveled, and exempt from simplification. (Using the nearest existing
    # vertex instead overshot the stop by up to a few hundred metres where simplification had thinned a straight street.)
    stop_dists = collections.defaultdict(set)
    for (_, _, sid, _), dists in pats:
        if sid: stop_dists[sid].update(dists.tolist())
    sh = [read_shapes(z, set(stop_dists))]
    if rail: sh.append(read_shapes(rail['zip'], {k[2:] for k in stop_dists if k.startswith('R:')}, 'R:'))
    sh = pd.concat(sh).sort_values(['shape_id', 'shape_pt_sequence'])
    shapes, shape_idx, stop_vtx = [], {}, {}
    for sid, g in sh.groupby('shape_id', sort=False):
        la, lo, dd = g.shape_pt_lat.to_numpy(), g.shape_pt_lon.to_numpy(), g.shape_dist_traveled.to_numpy().astype(float)
        dd = np.maximum.accumulate(dd)                              # np.interp needs non-decreasing distances
        sd = np.clip(sorted(stop_dists[sid]), dd[0], dd[-1])
        ins = np.searchsorted(dd, sd, side='right')                 # stop points go after any vertex at the same distance
        la2, lo2 = np.insert(la, ins, np.interp(sd, dd, la)), np.insert(lo, ins, np.interp(sd, dd, lo))
        dd2 = np.insert(dd, ins, sd)
        at = ins + np.arange(len(ins))                              # where the inserted stop points ended up
        keep = (dd2 >= sd[0]) & (dd2 <= sd[-1])                     # only the stretch between the first and last stop
        la2, lo2, dd2, at = la2[keep], lo2[keep], dd2[keep], (np.cumsum(keep) - 1)[at]  # (rail is cut at the city limits)
        k = rdp(proj(la2, lo2), SHAPE_TOLERANCE_M, force=at)
        pos = np.searchsorted(k, at)                                # their index after simplification
        shape_idx[sid] = len(shapes); shapes.append((la2[k], lo2[k], dd2[k]))
        stop_vtx[sid] = dict(zip(np.round(sorted(stop_dists[sid]), 3).tolist(), pos.tolist()))
    pat_shape = [shape_idx.get(sid, -1) for (_, _, sid, _), _ in pats]
    pat_vtx = [[stop_vtx[sid][round(x, 3)] for x in dists.tolist()] if sid in shape_idx else [0] * len(dists)
               for (_, _, sid, _), dists in pats]

    arrays = {
        'stopLat': np.round(slat * 1e7).astype(np.int32), 'stopLon': np.round(slon * 1e7).astype(np.int32),
        'stopStation': stop_station, 'stopNode': stop_node, 'stopNodeStepFree': stop_node_sf, 'stopLiftSecs': stop_lift_s,
        'stopStepFreeSrc': stop_sf_src,
        'stationName': np.array(stn_names, np.uint32),
        'stationLat': np.round(np.array(stn_lat) * 1e7).astype(np.int32), 'stationLon': np.round(np.array(stn_lon) * 1e7).astype(np.int32),
        'fpOff': fp_off, 'fpTo': fp_to, 'fpDist': fp_d, 'fpDistStepFree': fp_dsf,
        'patOff': np.cumsum([0] + [len(k[3]) for k, _ in pats]).astype(np.uint32),
        'patStops': np.array([s for k, _ in pats for s in k[3]], np.uint16),
        'patVtx': np.array([v for vt in pat_vtx for v in vt], np.uint32),
        'patLine': np.array([k[0] for k, _ in pats], np.uint16),
        'patHeadsign': np.array([S(k[1]) for k, _ in pats], np.uint32),
        'patShape': np.array(pat_shape, np.int32),
        'profOff': np.cumsum([0] + [len(p) // 2 for p in profs]).astype(np.uint32),
        'profArr': np.array([x for p in profs for x in p[:len(p) // 2]], np.int32),
        'profDep': np.array([x for p in profs for x in p[len(p) // 2:]], np.int32),
        'shpOff': np.cumsum([0] + [len(s[0]) for s in shapes]).astype(np.uint32),
        'shpLat': np.round(np.concatenate([s[0] for s in shapes]) * 1e7).astype(np.int32),
        'shpLon': np.round(np.concatenate([s[1] for s in shapes]) * 1e7).astype(np.int32),
    }
    for t, lst in day_trips.items():
        lst.sort()
        arrays[f'trip_{t}_start'] = np.array([x[0] for x in lst], np.int32)
        arrays[f'trip_{t}_pat'] = np.array([x[1] for x in lst], np.uint32)
        arrays[f'trip_{t}_prof'] = np.array([x[2] for x in lst], np.uint32)

    # Lines layer: for each line and direction, the shape most trips use.
    use = collections.Counter()
    for lst in day_trips.values():
        for _, p, _ in lst:
            if pat_shape[p] >= 0: use[(pats[p][0][0], pat_shape[p])] += 1
    for li, line in enumerate(lines):
        mine = sorted(((n, shp) for (l2, shp), n in use.items() if l2 == li), reverse=True)
        line['shapes'] = [shp for _, shp in mine[:2]]
    header = {
        'kind': 'transit', 'format': 1, 'strings': S.list, 'lines': lines, 'agencies': agencies,
        'feed': {'url': GTFS_URL, 'from': first.isoformat(), 'to': last.isoformat(), 'license': 'CC BY 4.0, Wiener Linien',
                 'rail': rail and rail['feed']},
        'railNoStepFree': sorted(rail_blocked),
        'dayTypes': {t: {'date': d.isoformat(), 'trips': len(day_trips[t])} for t, (d, _) in ref.items()},
        'maxTransferM': MAX_TRANSFER_M, 'liftPenaltyS': LIFT_PENALTY_S,
        'counts': {'stops': len(used), 'stations': len(stations), 'patterns': len(pats), 'profiles': len(profs), 'shapes': len(shapes)},
    }
    print(f'  {len(lines)} lines, {len(pats):,} patterns, {len(profs):,} time profiles, {len(shapes)} shapes')
    return header, arrays


# ============================== new paths ==============================
# Paths OSM lacks, laid over the OSM network instead of merged into it: the walk file stays exactly as it was, so with
# the page's toggles off, routes are the same as without this file.

def model_branch(name):
    """One GeoJSON file's features, from the model branch as last fetched."""
    r = subprocess.run(['git', 'show', f'{NEW_REMOTE}/{NEW_BRANCH}:{NEW_DIR}/{name}'], cwd=ROOT, capture_output=True)
    if r.returncode: raise FileNotFoundError(r.stderr.decode().strip())
    return json.loads(r.stdout)['features']


class Lines:
    """Lines in metres with a spatial index, to ask how much of another line follows them."""
    def __init__(self, geoms): self.g = np.array(geoms, object); self.tree = shapely.STRtree(self.g)

    @staticmethod
    def _bearing(g, at, length):
        p = shapely.get_coordinates(shapely.line_interpolate_point(g, np.maximum(at - 1, 0)))
        q = shapely.get_coordinates(shapely.line_interpolate_point(g, np.minimum(at + 1, length)))
        return np.degrees(np.arctan2(q[:, 1] - p[:, 1], q[:, 0] - p[:, 0]))

    def followed(self, line):
        """Which points along `line` (every 2 m or so) are within MATCH_M of one of these lines and head the same way."""
        at = np.linspace(0, line.length, max(3, int(line.length / 2)))
        pts = shapely.line_interpolate_point(line, at)
        i, j = self.tree.query(pts, predicate='dwithin', distance=MATCH_M)
        turn = (self._bearing(np.full(len(i), line, object), at[i], line.length)
                - self._bearing(self.g[j], shapely.line_locate_point(self.g[j], pts[i]), shapely.length(self.g[j])))
        out = np.zeros(len(at), bool)
        out[i[np.abs((turn + 90) % 180 - 90) <= MATCH_DEG]] = True
        return out


def restricted(t):
    """OSM has the way but closes it to the public: the page doesn't route on these."""
    return bool(t.get('highway')) and t['highway'] not in NOT_WALKABLE and (t.get('foot') == 'no' or t.get('access') == 'private')


def build_new_paths(city_path, wa, ta):
    """Official paths missing from OSM, and the ones our models found, as extra ways on top of the walk network `wa`.

    Node numbers carry on from the walk file's. Each new path joins OSM's ways where GIP says it meets one (or, for the
    models' routes, at its ends); a joint in the middle of an OSM edge comes with a copy of that edge running through it.
    """
    print(f'New paths from {NEW_REMOTE}/{NEW_BRANCH}')
    r = subprocess.run(['git', 'fetch', '--quiet', NEW_REMOTE, NEW_BRANCH], cwd=ROOT, capture_output=True)
    if r.returncode: print('  could not check GitHub for a newer version; using the last one fetched')
    try:
        gip, gaps = (model_branch(f'{n}.geojson') for n in ('gip_walk_network_vienna_labelled', 'missing_paths_vienna_labelled'))
        picks = {m: [f for f in model_branch(f'model{m}_drawn_routes.geojson') if f['properties']['hit']] for m in MODELS}
    except FileNotFoundError as e:
        print('  skipped:', e)
        return None
    commit = subprocess.run(['git', 'rev-parse', f'{NEW_REMOTE}/{NEW_BRANCH}'], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    # ---- the OSM network, in metres ----
    scale = np.array([111320 * math.cos(math.radians(48.2)), 111320])
    metres = lambda c: np.asarray(c, float)[..., :2] * scale
    lat, lon = wa['nodeLat'] / 1e7, wa['nodeLon'] / 1e7
    off, wn = wa['wayOff'].astype(np.int64), wa['wayNodes'].astype(np.int64)
    way_of = np.repeat(np.arange(len(off) - 1), np.diff(off))
    xy = metres(np.c_[lon, lat])
    osm = Lines(shapely.linestrings(xy[wn], indices=way_of))
    seg = np.nonzero((way_of[1:] == way_of[:-1]) & (wn[1:] != wn[:-1]))[0]     # way-node k to k + 1
    edges = shapely.linestrings(np.stack([xy[wn[seg]], xy[wn[seg + 1]]], 1))
    edge_tree = shapely.STRtree(edges)
    closed = Lines([shapely.LineString(metres([(p['lon'], p['lat']) for p in w['geometry']]))
                    for w in json.load(open(city_path))['elements']
                    if w.get('type') == 'way' and restricted(w.get('tags', {})) and len(w.get('geometry') or []) > 1])

    # ---- which paths to take ----
    share = lambda parts, lines: np.concatenate([lines.followed(p) for p in parts]).mean()
    ll7 = lambda c: (round(c[0] * 1e7), round(c[1] * 1e7))
    paths, official, left_out = [], {}, collections.Counter()
    for f in gaps:
        p, parts = f['properties'], f['geometry']['coordinates']
        g = [shapely.LineString(metres(c)) for c in parts]
        if share(g, osm) >= COVERED: left_out['official, now in OSM'] += 1; continue
        if share(g, closed) >= COVERED: left_out['official, private in OSM'] += 1; continue
        official[p['gap_id']] = (p, shapely.union_all(g))
        paths.append(({'src': F_OFFICIAL, 'gap': p['gap_id'], 'type': p['path_type'], 'len': round(sum(x.length for x in g)),
                       'ranks': {m: p[f'model{m}Rank'] for m in MODELS if p[f'model{m}Rank']}}, p['highway'] == 'steps', parts))
    found = {}
    for m in MODELS:
        for f in picks[m]:
            gap = f['properties']['official_path_id']
            if gap not in found: found[gap] = (m, [])
            if found[gap][0] == m: found[gap][1].append(f)
    for gap, (m, fs) in found.items():
        if gap not in official: left_out['model, its official path is left out'] += len(fs); continue
        p, g = official[gap]
        kept = None
        for f in sorted(fs, key=lambda f: f['properties']['rank']):
            line = shapely.LineString(metres(f['geometry']['coordinates']))
            on_osm = osm.followed(line)
            pts = shapely.line_interpolate_point(line, np.linspace(0, line.length, len(on_osm)))
            near_osm = np.zeros(len(pts), bool)
            near_osm[osm.tree.query(pts, predicate='dwithin', distance=MATCH_M)[0]] = True
            if on_osm.mean() >= COVERED: left_out['model, follows an OSM way'] += 1; continue
            # A pick counts as verified for matching an official path, but the route drawn for it can run on past that
            # path. Take it only if the rest follows ways OSM has.
            if (near_osm | (shapely.distance(pts, g) <= MATCH_M)).mean() < COVERED: left_out['model, mostly unverified ground'] += 1; continue
            if kept is not None and shapely.intersection(line, kept).length >= COVERED * line.length:
                left_out['model, repeats a better-ranked pick'] += 1; continue
            kept = line.buffer(3) if kept is None else kept.union(line.buffer(3))
            paths.append(({'src': F_MODEL, 'gap': gap, 'type': p['path_type'], 'len': round(line.length), 'model': m,
                           'rank': f['properties']['rank']}, p['highway'] == 'steps', [f['geometry']['coordinates']]))

    # ---- nodes, and the joints between them and the OSM network ----
    meets_osm = {ll7(c) for f in gip if f['properties']['osmStatus'] == 'inOsm'
                 for c in (f['geometry']['coordinates'][0], f['geometry']['coordinates'][-1])}
    N = len(lat)
    n_lon, n_lat, node = [], [], {}                     # new nodes; (source, position) -> node number
    def new_node(x7, y7): n_lon.append(x7); n_lat.append(y7); return N + len(n_lon) - 1
    ways = []                                           # (node numbers, flags, index into `paths` or -1, elevations or None)
    on_edge = collections.defaultdict(dict)             # edge -> {position along it: node number}
    joint = {}
    def join(n, limit):
        """The node (OSM's own, or a new one on the nearest OSM edge) that new node n joins, or None."""
        if joint.get(n) is None:
            here = shapely.Point(metres((n_lon[n - N] / 1e7, n_lat[n - N] / 1e7)))
            hit = edge_tree.query_nearest(here, max_distance=limit, all_matches=False)
            if not len(hit): return None
            e = int(hit[0]); L = edges[e].length
            at = edges[e].project(here)
            if at < 0.5: joint[n] = int(wn[seg[e]])
            elif at > L - 0.5: joint[n] = int(wn[seg[e] + 1])
            else:
                at = round(at, 1)
                if at not in on_edge[e]:
                    q = shapely.get_coordinates(edges[e].interpolate(at))[0] / scale
                    on_edge[e][at] = new_node(*ll7(q))
                joint[n] = on_edge[e][at]
        return joint[n]

    joined = collections.Counter()
    for pi, (info, steps, parts) in enumerate(paths):
        src, fl, ends = info['src'], info['src'] | (F_STEPFREE_BLOCKED if steps else 0), set()
        for c in parts:
            ids = []
            for x in map(ll7, c):
                if (src, x) not in node: node[(src, x)] = new_node(*x)
                if not ids or ids[-1] != node[(src, x)]: ids.append(node[(src, x)])
            spurs = []
            for k, n in enumerate(ids):
                end = k in (0, len(ids) - 1)
                at_gip = src == F_OFFICIAL and (n_lon[n - N], n_lat[n - N]) in meets_osm
                if not end and not at_gip: continue
                j = join(n, JOIN_MODEL_M if src == F_MODEL else JOIN_GIP_M if at_gip else JOIN_END_M)
                if j is not None: spurs.append((k, n, j)); ends.add(j)
            first = [j for k, _, j in spurs if k == 0]; last = [j for k, _, j in spurs if k == len(ids) - 1 and k]
            ways.append((first + ids + last, fl, pi, None))
            ways += [([n, j], fl, pi, None) for k, n, j in spurs if 0 < k < len(ids) - 1]
        info['joins'] = len(ends)
        joined[src, min(len(ends), 2)] += 1
    # A copy of each OSM edge that gained joints, running through them in order.
    base_ele = wa['wayEle']
    for e, at in on_edge.items():
        k, L = seg[e], edges[e].length
        pos = sorted(at)
        z0, z1 = int(base_ele[k]), int(base_ele[k + 1])
        z = [-32768 if -32768 in (z0, z1) else round(z0 + (z1 - z0) * t / L) for t in [0, *pos, L]]
        ways.append(([int(wn[k]), *(at[t] for t in pos), int(wn[k + 1])], int(wa['wayFlags'][way_of[k]]) | F_NEW, -1, z))

    # ---- elevation: from the terrain, except joints, which lie on an OSM way (perhaps a bridge) ----
    ele = dem_elevations(np.array(n_lat) / 1e7, np.array(n_lon) / 1e7) * 10
    node_ele = np.where(np.isnan(ele), -32768, np.round(ele)).astype(int)
    touch = {}
    for ids, _, pi, z in ways:
        if z: touch.update((n, zz) for n, zz in zip(ids, z) if n >= N)
    first_at = {}
    used = np.unique([n for ids, *_ in ways for n in ids if n < N])
    for k in np.nonzero(np.isin(wn, used))[0]: first_at.setdefault(int(wn[k]), int(base_ele[k]))
    z_of = lambda n: first_at[n] if n < N else touch.get(n, node_ele[n - N])

    arrays = {
        'nodeLat': np.array(n_lat, np.int32), 'nodeLon': np.array(n_lon, np.int32),
        'wayOff': np.cumsum([0] + [len(w[0]) for w in ways]).astype(np.uint32),
        'wayNodes': np.array([n for w in ways for n in w[0]], np.uint32),
        'wayEle': np.array([z for ids, _, _, zz in ways for z in (zz or map(z_of, ids))], np.int16),
        'wayFlags': np.array([w[1] for w in ways], np.uint8),
        'wayPath': np.array([w[2] for w in ways], np.int32),
    }

    # ---- transfers between stops that the new paths shorten, for each choice of toggles ----
    both = {'lat': np.r_[lat, arrays['nodeLat'] / 1e7], 'lon': np.r_[lon, arrays['nodeLon'] / 1e7],
            'off': np.r_[off, off[-1] + arrays['wayOff'][1:].astype(np.int64)], 'wnodes': np.r_[wn, arrays['wayNodes'].astype(np.int64)],
            'flags': np.r_[wa['wayFlags'], arrays['wayFlags']]}
    better, cols = collections.defaultdict(dict), []
    for sf, stops, extra in ((False, ta['stopNode'], None), (True, ta['stopNodeStepFree'], ta['stopLiftSecs'] * WALK_SPEED)):
        base = footpaths(walk_matrix(both, sf), stops, extra)
        for new in (F_OFFICIAL, F_MODEL, F_NEW):
            cols.append(col := f'fpDist{"StepFree" if sf else ""}_{new}')
            for pair, d in footpaths(walk_matrix(both, sf, new), stops, extra).items():
                if round(d) < round(base.get(pair, 65535)): better[pair][col] = min(65534, round(d))
    pairs = sorted(better)
    arrays['fpFrom'] = np.array([i for i, _ in pairs], np.uint16); arrays['fpTo'] = np.array([j for _, j in pairs], np.uint16)
    for col in cols: arrays[col] = np.array([better[p].get(col, 65535) for p in pairs], np.uint16)

    infos = [p[0] for p in paths]
    stat = {k: {'n': sum(p['src'] == s for p in infos), 'km': round(sum(p['len'] for p in infos if p['src'] == s) / 1000, 1)}
            for k, s in (('official', F_OFFICIAL), ('model', F_MODEL))}
    for k, s in (('official', F_OFFICIAL), ('model', F_MODEL)):
        print(f'  {k}: {stat[k]["n"]:,} paths, {stat[k]["km"]} km; {joined[s, 2]:,} join OSM at two or more places, '
              f'{joined[s, 1]} at one, {joined[s, 0]} at none')
    print('  left out:', dict(left_out))
    print(f'  {len(ways):,} ways, {len(n_lat):,} nodes; {len(pairs):,} transfers between stops get shorter')
    header = {'kind': 'newpaths', 'format': 1, 'paths': infos, 'walkNodes': N, 'counts': stat,
              'source': {'branch': NEW_BRANCH, 'commit': commit, 'official': GIP_SOURCE, 'leftOut': dict(left_out), **stat}}
    return header, arrays


# ============================== output ==============================

def build_boundary():
    """Vienna's city limits as a small GeoJSON FeatureCollection (coordinates rounded to ~0.1 m)."""
    d = json.loads(fetch(BOUNDARY_URL, CACHE / 'vienna_boundary.geojson').read_text())
    f = d['features'][0]
    assert f['properties'].get('osm_id') == 109166 and f['geometry']['type'] in ('Polygon', 'MultiPolygon'), f['properties']
    rnd = lambda c: [round(c[0], 6), round(c[1], 6)] if isinstance(c[0], float) else [rnd(x) for x in c]
    out = {'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'geometry': {'type': f['geometry']['type'],
           'coordinates': rnd(f['geometry']['coordinates'])}, 'properties': {'name': 'Wien', 'source': 'OpenStreetMap relation 109166'}}]}
    return json.dumps(out, separators=(',', ':')).encode()


def write(name, blob, out):
    gz = gzip.compress(blob, compresslevel=9, mtime=0)
    fn = f'bin/{name}.{hashlib.sha256(gz).hexdigest()[:12]}.bin.gz'
    (out / fn).write_bytes(gz)
    print(f'  {fn}: {len(blob) / 1e6:.1f} MB raw, {len(gz) / 1e6:.1f} MB gzipped')
    return fn


def publish(ub):
    dest = ub / 'posts' / 'vienna'
    print('Copying the page into', dest)
    for sub in ('vendor', 'data'):
        shutil.rmtree(dest / sub, ignore_errors=True)
    (dest / 'data').mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / 'pedestrian-map.html', dest / 'index.html')
    shutil.copytree(ROOT / 'vendor', dest / 'vendor')
    shutil.copytree(OUT, dest / 'data' / 'web')
    (dest / 'README.txt').write_text(
        'Generated by CapstonePath (tools/build_web_data.py --urbanblogs) - do not edit here.\n\n'
        'index.html is CapstonePath\'s pedestrian-map.html; data/web/ is its compiled walk network and Wiener Linien timetable.\n'
        'Eleventy copies this folder as-is (see .eleventy.js). Rebuild in a CapstonePath checkout, then commit this folder.\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--city', default=ROOT / 'data' / 'city.json', type=Path)
    ap.add_argument('--gtfs', type=Path, help='Wiener Linien GTFS zip (default: the latest from Wiener Linien, cached in data/cache/)')
    ap.add_argument('--fetch-only', action='store_true', help='only check for and download newer feeds, then stop')
    ap.add_argument('--urbanblogs', type=Path, help='UrbanBlogs checkout to copy the finished page into (as /posts/vienna/)')
    ap.add_argument('--new-paths-only', action='store_true',
                    help='rebuild only the new paths, on top of the walk and transit files already in data/web/')
    a = ap.parse_args()

    if a.new_paths_only:
        manifest = json.loads((OUT / 'manifest.json').read_text())
        files = manifest['files']
        (_, wa), (th, ta) = (unpack(gzip.decompress((OUT / files[k]).read_bytes())) for k in ('walk', 'transit'))
        built = build_new_paths(a.city, wa, ta)
        if built is None: sys.exit('The new paths could not be read, so nothing was changed.')
        old = files.get('newpaths')
        files['newpaths'] = write('newpaths', pack(*built), OUT)
        if old and old != files['newpaths']: (OUT / old).unlink(missing_ok=True)
        manifest['newPaths'] = built[0]['source']
        (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=1))
        if a.urbanblogs: publish(a.urbanblogs.expanduser())
        return

    print('Checking feeds')
    gtfs = a.gtfs or fetch_latest(GTFS_URL, CACHE / 'gtfs_wienerlinien.zip')
    rail, rail_info = fetch_rail_gtfs()
    if rail is None: print('  rail feed skipped:', rail_info)
    if a.fetch_only: return

    wh, wa, walk = build_walk(a.city)
    bj = build_boundary()
    th, ta = build_transit(gtfs, walk, rail, rail_info if rail else None, json.loads(bj)['features'][0]['geometry'])
    built = build_new_paths(a.city, wa, ta)

    shutil.rmtree(OUT / 'bin', ignore_errors=True)
    (OUT / 'bin').mkdir(parents=True)
    files = {'walk': write('walk', pack(wh, wa), OUT), 'transit': write('transit', pack(th, ta), OUT)}
    if built: files['newpaths'] = write('newpaths', pack(*built), OUT)
    files['boundary'] = fn = f'bin/boundary.{hashlib.sha256(bj).hexdigest()[:12]}.geojson'
    (OUT / fn).write_bytes(bj)
    print(f'  {fn}: {len(bj) / 1e3:.0f} kB')
    manifest = {'generated_at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'), 'files': files,
                'osm_timestamp': wh['osm_timestamp'], 'gtfs': th['feed'], 'dayTypes': th['dayTypes'],
                'newPaths': built and built[0]['source']}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    if a.urbanblogs: publish(a.urbanblogs.expanduser())


if __name__ == '__main__':
    sys.exit(main())
