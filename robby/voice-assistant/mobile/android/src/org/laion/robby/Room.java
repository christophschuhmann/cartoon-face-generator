package org.laion.robby;

import android.Manifest;
import android.app.Activity;
import android.content.Context;
import android.content.pm.PackageManager;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;
import android.util.Base64;
import android.view.View;
import android.view.WindowInsets;
import android.webkit.*;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.security.KeyStore;
import java.util.Arrays;
import javax.crypto.Cipher;
import javax.crypto.KeyGenerator;
import javax.crypto.SecretKey;
import javax.crypto.spec.GCMParameterSpec;

public final class Room extends Activity {
    private WebView page;
    private PermissionRequest pending;
    private boolean background, awaitingMic, requestedLive, notifyPermission;
    private void deliverPermission(){
        if(background || !notifyPermission || isFinishing() || !hasWindowFocus())return;
        notifyPermission=false;
        boolean ok=checkSelfPermission(Manifest.permission.RECORD_AUDIO)==PackageManager.PERMISSION_GRANTED;
        page.evaluateJavascript("window.robbyPermission?.("+ok+","+requestedLive+")",null);
    }
    @Override public void onWindowFocusChanged(boolean focus){super.onWindowFocusChanged(focus);if(focus)deliverPermission();}
    private static final String ROOM = "/desk-robot/mobile/";

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        page = new WebView(this);
        page.setBackgroundColor(Color.rgb(245,245,236));
        android.widget.FrameLayout root = new android.widget.FrameLayout(this);
        root.setBackgroundColor(Color.rgb(245,245,236));
        root.addView(page);
        setContentView(root);
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR | View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR);
        root.setOnApplyWindowInsetsListener((v,insets) -> {
            v.setPadding(insets.getSystemWindowInsetLeft(),insets.getSystemWindowInsetTop(),
                         insets.getSystemWindowInsetRight(),insets.getSystemWindowInsetBottom());
            return WindowInsets.CONSUMED;
        });
        if (android.os.Build.VERSION.SDK_INT < 30) root.setOnApplyWindowInsetsListener(null);
        WebSettings settings = page.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        settings.setMediaPlaybackRequiresUserGesture(false);
        page.addJavascriptInterface(new Vault(this), "RobbyVault");
        page.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView w, WebResourceRequest r) {
                return !trusted(r.getUrl()) || !ROOM.equals(r.getUrl().getPath());
            }
            @Override public WebResourceResponse shouldInterceptRequest(WebView w, WebResourceRequest r) {
                Uri uri=r.getUrl();
                if(!trusted(uri)) return denied();
                String path=uri.getPath();
                if(("/desk-robot/api/memory".equals(path) || "/desk-robot/roboteur/profiles".equals(path)) && "POST".equals(r.getMethod()))return null;
                if(!"GET".equals(r.getMethod()))return denied();
                String asset;
                if(ROOM.equals(path))asset="static/mobile/index.html";
                else if(path!=null && path.matches("/static/(mobile/)?[a-zA-Z0-9._-]+"))asset=path.substring(1);
                else if(path!=null && (path.matches("/static/speaker-models/(silero_vad|wespeaker_uint8)\\.onnx")
                    || path.matches("/static/vendor/onnxruntime/(ort\\.min\\.js|ort-wasm-simd-threaded\\.(wasm|mjs))")))asset=path.substring(1);
                else if(path!=null && (path.equals("/static/deps/mediapipe-vision-0.10.21.js") ||
                    path.equals("/static/deps/face_landmarker.task") || path.equals("/static/deps/wasm/vision_wasm_nosimd_internal.js") ||
                    path.equals("/static/deps/wasm/vision_wasm_nosimd_internal.wasm")))asset=path.substring(1);
                else return denied();
                String mime=asset.endsWith(".wasm")?"application/wasm":asset.endsWith(".onnx")?"application/octet-stream":
                    (asset.endsWith(".js")||asset.endsWith(".mjs"))?"application/javascript":asset.endsWith(".css")?"text/css":
                    asset.endsWith(".png")?"image/png":asset.endsWith(".html")?"text/html":"application/json";
                try{return new WebResourceResponse(mime,(asset.endsWith(".png")||asset.endsWith(".wasm")||asset.endsWith(".onnx"))?null:"utf-8",getAssets().open(asset));}
                catch(IOException ex){return denied();}
            }
        });
        page.setWebChromeClient(new WebChromeClient() {
            @Override public void onPermissionRequest(PermissionRequest r) {
                if(background || !trusted(r.getOrigin()) || pending!=null){r.deny();return;}
                java.util.ArrayList<String> missing=new java.util.ArrayList<>();
                for(String resource:r.getResources()){
                    String perm=mediaPermission(resource);
                    if(perm!=null && checkSelfPermission(perm)!=PackageManager.PERMISSION_GRANTED)missing.add(perm);
                }
                if(missing.isEmpty()){grantMedia(r);return;}
                pending=r;
                requestPermissions(missing.toArray(new String[0]),71);
            }
            @Override public void onPermissionRequestCanceled(PermissionRequest r){if(pending==r)pending=null;}
        });
        page.loadUrl(BuildHost.ORIGIN+ROOM);
    }
    private static String mediaPermission(String resource){
        if(PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(resource))return Manifest.permission.RECORD_AUDIO;
        if(PermissionRequest.RESOURCE_VIDEO_CAPTURE.equals(resource))return Manifest.permission.CAMERA;
        return null;
    }
    private void grantMedia(PermissionRequest r){
        java.util.ArrayList<String> granted=new java.util.ArrayList<>();
        for(String resource:r.getResources()){
            String perm=mediaPermission(resource);
            if(perm!=null && checkSelfPermission(perm)==PackageManager.PERMISSION_GRANTED)granted.add(resource);
        }
        if(granted.isEmpty())r.deny();else r.grant(granted.toArray(new String[0]));
    }
    private static boolean trusted(Uri uri){
        return uri!=null && "https".equals(uri.getScheme()) && Uri.parse(BuildHost.ORIGIN).getAuthority().equals(uri.getAuthority());
    }
    private static WebResourceResponse denied(){
        return new WebResourceResponse("text/plain","utf-8",403,"Forbidden",null,new ByteArrayInputStream(new byte[0]));
    }
    @Override public void onRequestPermissionsResult(int code,String[] permissions,int[] results){
        super.onRequestPermissionsResult(code,permissions,results);
        if(code==72 && awaitingMic){
            awaitingMic=false;notifyPermission=true;page.post(this::deliverPermission);
        }
        if(code==71 && pending!=null){
            PermissionRequest r=pending;pending=null;
            grantMedia(r);
        }
    }
    @Override public void onResume(){super.onResume();background=false;page.onResume();page.post(this::deliverPermission);}
    @Override public void onPause(){
        background=true;
        if(pending==null)page.evaluateJavascript("window.robbySuspend?.()",null);
        page.onPause();super.onPause();
    }
    @Override public void onStop(){
        super.onStop();
        requestedLive=false;
        if(pending!=null){pending.deny();pending=null;}
        page.evaluateJavascript("window.robbySuspend?.()",null);
    }
    @Override public void onDestroy(){page.removeJavascriptInterface("RobbyVault");page.destroy();super.onDestroy();}
    @Override public void onBackPressed(){page.evaluateJavascript("Boolean(window.robbyBack?.())",v->{if(!"true".equals(v))finish();});}

    public static final class Vault {
        private final Room room;
        private final SharedPreferences prefs;
        @JavascriptInterface public boolean hasMicrophone(){
            return room.checkSelfPermission(Manifest.permission.RECORD_AUDIO)==PackageManager.PERMISSION_GRANTED;
        }
        @JavascriptInterface public void requestMicrophone(boolean live){
            room.runOnUiThread(()->{
                if(room.background||room.awaitingMic)return;
                room.requestedLive=live;room.awaitingMic=true;
                room.requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO},72);
            });
        }
        private static final String ALIAS="robby-mobile-provider-keys";
        Vault(Room c){room=c;prefs=c.getSharedPreferences("private-keys",Context.MODE_PRIVATE);}
        private static boolean valid(String name){return "googleKey".equals(name)||"routerKey".equals(name)||"labProfileKey".equals(name);}
        private static SecretKey key() throws Exception{
            KeyStore ks=KeyStore.getInstance("AndroidKeyStore");ks.load(null);
            if(!ks.containsAlias(ALIAS)){
                KeyGenerator g=KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES,"AndroidKeyStore");
                g.init(new KeyGenParameterSpec.Builder(ALIAS,KeyProperties.PURPOSE_ENCRYPT|KeyProperties.PURPOSE_DECRYPT)
                    .setBlockModes(KeyProperties.BLOCK_MODE_GCM).setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE).build());
                return g.generateKey();
            }
            return (SecretKey)ks.getKey(ALIAS,null);
        }
        @JavascriptInterface public synchronized String read(String name){
            String encoded=valid(name)?prefs.getString(name,null):null;
            if(encoded==null)return "";
            try{
                byte[] raw=Base64.decode(encoded,Base64.NO_WRAP);
                Cipher c=Cipher.getInstance("AES/GCM/NoPadding");
                c.init(Cipher.DECRYPT_MODE,key(),new GCMParameterSpec(128,raw,0,12));
                return new String(c.doFinal(raw,12,raw.length-12),java.nio.charset.StandardCharsets.UTF_8);
            }catch(Exception e){return "";}
        }
        @JavascriptInterface public synchronized boolean write(String name,String value){
            if(!valid(name)||value==null||value.length()>512)return false;
            if(value.isEmpty())return prefs.edit().remove(name).commit();
            try{
                Cipher c=Cipher.getInstance("AES/GCM/NoPadding");c.init(Cipher.ENCRYPT_MODE,key());
                byte[] iv=c.getIV(),body=c.doFinal(value.getBytes(java.nio.charset.StandardCharsets.UTF_8));
                byte[] raw=Arrays.copyOf(iv,iv.length+body.length);
                System.arraycopy(body,0,raw,iv.length,body.length);
                return prefs.edit().putString(name,Base64.encodeToString(raw,Base64.NO_WRAP)).commit();
            }catch(Exception e){return false;}
        }
    }
}
