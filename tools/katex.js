const k=require('katex');let s='';process.stdin.on('data',d=>s+=d).on('end',()=>{
 console.log(JSON.stringify(JSON.parse(s).map(([t,d])=>k.renderToString(t,{displayMode:d,throwOnError:true,output:'html'}))))})
