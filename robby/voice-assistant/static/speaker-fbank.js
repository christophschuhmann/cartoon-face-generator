// 16 kHz Kaldi-compatible 80-bin log Mel filterbanks for the WeSpeaker ONNX frontend.
const speakerFbank = (() => {
  const size = 512, frame = 400, stride = 160, bins = 80;
  const hamming = Float64Array.from({length:frame}, (_,i) => .54 - .46*Math.cos(2*Math.PI*i/(frame-1)));
  const rev = Array.from({length:size}, (_,i) => {
    let n=0;
    for (let j=i, bits=0; bits<9; bits++,j>>=1) n=(n<<1)|(j&1);
    return n;
  });
  const cosine = Float64Array.from({length:size/2}, (_,i) => Math.cos(-2*Math.PI*i/size));
  const sine = Float64Array.from({length:size/2}, (_,i) => Math.sin(-2*Math.PI*i/size));
  const mel = hz => 1127*Math.log1p(hz/700);
  const delta = (mel(8000)-mel(20))/(bins+1);
  const melWeights = Array.from({length:bins}, (_,band) => {
    const center = mel(20)+(band+1)*delta, weights = [];
    for (let k=0;k<size/2;k++) {
      const weight = 1-Math.abs(mel(16000*k/size)-center)/delta;
      if (weight>0) weights.push([k,weight]);
    }
    return weights;
  });
  return function(pcm) {
    const count = 1+Math.floor((pcm.length-frame)/stride);
    const out = new Float32Array(count*bins), means = new Float64Array(bins);
    const re = new Float64Array(size), im = new Float64Array(size);
    for (let f=0;f<count;f++) {
      const off=f*stride;
      let mean=0;
      for(let j=0;j<frame;j++) mean+=pcm[off+j];
      mean/=frame;
      re.fill(0); im.fill(0);
      let previous=pcm[off]-mean;
      for(let j=0;j<frame;j++) {
        const sample=pcm[off+j]-mean;
        re[rev[j]]=(sample-.97*previous)*32768*hamming[j];
        previous=sample;
      }
      for(let span=2;span<=size;span*=2) {
        const half=span/2;
        for(let base=0;base<size;base+=span) {
          for(let j=0;j<half;j++) {
            const a=base+j, b=a+half, k=j*size/span;
            const x=re[b]*cosine[k]-im[b]*sine[k], y=re[b]*sine[k]+im[b]*cosine[k];
            re[b]=re[a]-x; im[b]=im[a]-y; re[a]+=x; im[a]+=y;
          }
        }
      }
      for(let j=0;j<size/2;j++) re[j]=re[j]*re[j]+im[j]*im[j];
      for(let band=0;band<bins;band++) {
        let p=0;
        for(const [k,w] of melWeights[band]) p+=re[k]*w;
        out[f*bins+band]=Math.log(Math.max(1.1920929e-7,p));
        means[band]+=out[f*bins+band];
      }
    }
    for(let i=0;i<out.length;i++) out[i]-=means[i%bins]/count;
    return out;
  };
})();
