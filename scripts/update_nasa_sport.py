#!/usr/bin/env python3
"""Download public NASA SPoRT float GeoTIFFs, publish a bounded static PNG snapshot."""
import argparse
import datetime as dt
import hashlib
from html.parser import HTMLParser
import json
import pathlib
import re
import shutil
import tempfile
import urllib.request
from urllib.parse import urlsplit

import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()
BASE = "https://nssrgeo.ndc.nasa.gov/SPoRT/modeling/lis/conus3km/geotiff/"
PRODUCTS = {
    "01": ("rsm_0-10cm", "rsm0-10cm", "rsm"),
    "02": ("rsm_0-2m", "rsm0-2m", "rsm"),
    "03": ("vsm_percentiles", "vsm0-10cm_percentile", "percentile"),
    "04": ("vsm_percentiles", "vsm0-40cm_percentile", "percentile"),
    "06": ("vsm_percentiles", "vsm0-200cm_percentile", "percentile"),
}
# Correspond to the legacy HydroViewer classified legend, not official NASA artwork.
PALETTES = {
    "rsm": (list(range(5, 100, 5)), "#9C9C9C #BAA8A8 #D9B2B2 #FABEBE #F08E81 #D45744 #B31F12 #BF4113 #DE8833 #F5D35B #E8FF66 #B4FF4A #7EFF29 #2B79FF #699BFF #99C4FF #B9E0FA #8E9DD4 #7566AD #6F458A".split()),
    "percentile": ([2,5,10,20,30,70,80,90,95,98], "#6b0000 #eb0000 #eb7500 #ffb366 #ffff66 #c8c8c8 #e1ffff #96d2fa #50a5f5 #2882f0 #1464d2".split()),
}
class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.names = set()
    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            href = dict(attrs).get('href', '')
            if href:
                self.names.add(href)

def fetch(url, max_bytes):
    req = urllib.request.Request(url, headers={"User-Agent":"HydroViewer-SPoRT/1.0 (public data retrieval)"})
    with urllib.request.urlopen(req, timeout=65) as response:
        final = urlsplit(response.geturl())
        if final.scheme != 'https' or final.netloc != 'nssrgeo.ndc.nasa.gov' or not final.path.startswith(urlsplit(BASE).path):
            raise ValueError("Unexpected redirect")
        if response.status != 200:
            raise ValueError("Non-200 NASA response")
        data = response.read(max_bytes + 1)
        if not data or len(data) > max_bytes:
            raise ValueError("Invalid download size")
        return data

def candidates(html, token, now):
    parser = Links()
    parser.feed(html)
    pattern = re.compile(r"(\d{8}_\d{4})_sport_lis_" + re.escape(token) + r"_conus3km_float_wgs84\.tif")
    matched = []
    for href in parser.names:
        match = pattern.fullmatch(href)
        if not match:
            continue
        try: valid = dt.datetime.strptime(match.group(1), "%Y%m%d_%H%M").replace(tzinfo=dt.timezone.utc)
        except ValueError: continue
        if valid <= now:
            matched.append((valid, href))
    return sorted(matched, reverse=True)

def rgb(color):
    return tuple(bytes.fromhex(color[1:]))

def render(source, destination, kind):
    raster = gdal.Open(str(source))
    if not raster or raster.RasterCount != 1 or raster.RasterXSize*raster.RasterYSize > 10_000_000:
        raise ValueError("Unexpected NASA raster layout")
    src_srs = raster.GetSpatialRef()
    wgs = osr.SpatialReference(); wgs.ImportFromEPSG(4326)
    if not src_srs or not src_srs.IsGeographic() or src_srs.GetAuthorityCode(None) != '4326':
        raise ValueError("Expected EPSG:4326 source")
    band = raster.GetRasterBand(1)
    if band.GetScale() not in (None,1) or band.GetOffset() not in (None,0):
        raise ValueError("Unexpected scaling")
    source_values = band.ReadAsArray()
    mask = np.isfinite(source_values) & (source_values != 9999)
    if band.GetNoDataValue() is not None:
        mask &= source_values != band.GetNoDataValue()
    valid = source_values[mask]
    if valid.size < 1000 or np.any((valid < 0) | (valid > 100)):
        raise ValueError("Unexpected percentage values; inspect source")
    # Reproject numerical grid (not a thumbnail with axes or borders), explicitly mask
    # source sentinel 9999. Preserve nearest-neighbor classification at native scale.
    clean = gdal.GetDriverByName('MEM').Create('', raster.RasterXSize, raster.RasterYSize, 1, gdal.GDT_Float32)
    clean.SetGeoTransform(raster.GetGeoTransform()); clean.SetProjection(raster.GetProjection())
    clean.GetRasterBand(1).SetNoDataValue(9999)
    clean.GetRasterBand(1).WriteArray(np.where(mask, source_values, 9999).astype(np.float32))
    warped = gdal.Warp('', clean, format='MEM', dstSRS='EPSG:3857', xRes=3000, yRes=3000,
                       resampleAlg='near', srcNodata=9999, dstNodata=9999)
    if not warped or warped.RasterXSize*warped.RasterYSize > 10_000_000:
        raise ValueError("Unexpected projected grid")
    a = warped.GetRasterBand(1).ReadAsArray()
    mask = np.isfinite(a) & (a >= 0) & (a <= 100)
    if not np.any(mask):
        raise ValueError("Empty projected grid")
    cuts, colors = PALETTES[kind]
    idx = np.searchsorted(cuts, np.where(mask,a,0), side='right')
    rgba = np.zeros((a.shape[0], a.shape[1], 4), dtype=np.uint8)
    rgba[mask,:3] = np.array([rgb(c) for c in colors],dtype=np.uint8)[idx[mask]]
    rgba[mask,3] = 255
    out = gdal.GetDriverByName('MEM').Create('', warped.RasterXSize, warped.RasterYSize, 4, gdal.GDT_Byte)
    for i,ci in enumerate([gdal.GCI_RedBand,gdal.GCI_GreenBand,gdal.GCI_BlueBand,gdal.GCI_AlphaBand]):
        out.GetRasterBand(i+1).SetColorInterpretation(ci)
        out.GetRasterBand(i+1).WriteArray(rgba[:,:,i])
    png = gdal.GetDriverByName('PNG').CreateCopy(str(destination), out, options=['ZLEVEL=6'])
    if png is None:
        raise ValueError("PNG generation failed")
    png = None
    transform = warped.GetGeoTransform()
    merc = osr.SpatialReference(); merc.ImportFromEPSG(3857)
    merc.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    inverse = osr.CoordinateTransformation(merc,wgs)
    x0,y0 = transform[0],transform[3]
    x1,y1 = x0+warped.RasterXSize*transform[1],y0+warped.RasterYSize*transform[5]
    west,north,_ = inverse.TransformPoint(x0,y0)
    east,south,_ = inverse.TransformPoint(x1,y1)
    if not (-180<=west<east<=180 and -85<south<north<85):
        raise ValueError("Bad geographic bounds")
    return [[south,west],[north,east]], float(valid.min()),float(valid.max())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=pathlib.Path,required=True)
    ap.add_argument('--fixtures',type=pathlib.Path,help='Local NASA listings/TIFFs for tests only')
    args=ap.parse_args()
    output=args.output.resolve()
    if output.exists():
        raise ValueError("Use a new output directory for an atomic build")
    output.parent.mkdir(parents=True, exist_ok=True)
    now=dt.datetime.now(dt.timezone.utc)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root=pathlib.Path(temp)
        site=root/'site'; dest=site/'nasa-sport-lis'; dest.mkdir(parents=True)
        lists={}
        products={}
        for pid,(directory,token,kind) in PRODUCTS.items():
            if directory not in lists:
                lists[directory]=(args.fixtures/(directory+'.txt')).read_text() if args.fixtures else fetch(BASE+directory+'/',2_000_000).decode('utf8')
            found=candidates(lists[directory],token,now)
            if not found:
                raise ValueError("No source match for "+pid)
            valid,name=found[0]
            if not args.fixtures and now-valid>dt.timedelta(days=7):
                raise ValueError("Source is older than seven days: "+pid)
            url=BASE+directory+'/'+name
            data=(args.fixtures/name).read_bytes() if args.fixtures else fetch(url,40_000_000)
            tif=root/name;tif.write_bytes(data)
            image=pid+'-'+valid.strftime('%Y%m%dT%H%MZ')+'.png'
            bounds,minimum,maximum=render(tif,dest/image,kind)
            products[pid]={"id":pid,"palette":kind,"valid_time":valid.strftime('%Y-%m-%dT%H:%M:%SZ'),
                           "image":image,"bounds":bounds,"source":url,
                           "source_sha256":hashlib.sha256(data).hexdigest(),"units":"percent",
                           "source_min":minimum,"source_max":maximum}
            print(pid,products[pid],flush=True)
            tif.unlink()
        manifest={"schema":1,"products":products}
        (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        (site/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>HydroViewer SPoRT data</title><h1>HydroViewer NASA SPoRT-LIS data</h1><p>Experimental processed imagery, source NASA SPoRT-LIS. <a href="nasa-sport-lis/manifest.json">Data manifest</a>.</p>')
        (site/'.nojekyll').touch()
        # Publish only a complete set. No source raster or temporary file is uploaded.
        shutil.move(str(site),str(output))
if __name__=='__main__':
    main()
