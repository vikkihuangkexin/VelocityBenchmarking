#!/usr/bin/env Rscript
# Actual R rendering. Fixed palette A; every full block has identical row centres.
args<-commandArgs(trailingOnly=TRUE)
PROJECT<-normalizePath(if(length(args)) args[[1]] else ".",mustWork=TRUE)
suppressPackageStartupMessages({library(ggplot2);library(grid);library(circlize)})
stopifnot(all(vapply(c("png","svglite","systemfonts"),requireNamespace,logical(1),quietly=TRUE)))
OUT<-file.path(PROJECT,"figures");dir.create(OUT,showWarnings=FALSE)
rank<-read.csv(file.path(PROJECT,"tables/accuracy_scores_ranks.csv"),check.names=FALSE)
summary<-read.csv(file.path(PROJECT,"tables/metric_summary_5050.csv"),check.names=FALSE)
sd<-read.csv(file.path(PROJECT,"tables/batch_sd_numeric_accuracy_order.csv"),check.names=FALSE)
palette<-read.csv(file.path(PROJECT,"config/method_colors.csv"))
order<-rank$method;N<-length(order)
stopifnot(N %in% c(26L,28L),!anyDuplicated(order),all(order %in% palette$method),
 !anyDuplicated(palette$method),!anyDuplicated(palette$hex))
colors<-setNames(palette$hex,palette$method)
fonts<-unique(systemfonts::system_fonts()$family)
choices<-c("Liberation Sans","Arial","Nimbus Sans","DejaVu Sans")
font<-if(any(choices %in% fonts)) choices[choices %in% fonts][[1]] else "sans"
layout_file<-tempfile(fileext=".pdf");cairo_pdf(layout_file,width=2,height=2,family=font);layout_id<-dev.cur()
H<-2.55+(N+.2)*(12-2.55)/(28+.2);LABEL_W<-2.05;RANK_W<-1.0;METRIC_W<-1.42;GAP<-.22;COL_GAP<-.14;STEP<-METRIC_W+COL_GAP;PAD<-.12;SD_W<-.88
block_span<-function(n) n*METRIC_W+(n-1)*COL_GAP
PRIMARY<-c("Angle consistency","CBDir","Transition V1","Ground-truth correlation")
CONSISTENCY<-c("Consistency score","ICCoh")
DOWN<-"Performance under downsampling"
title_names<-c("Angle consistency"="Angle\nconsistency","CBDir"="CBDir","Transition V1"="Transition\nV1",
 "Ground-truth correlation"="Ground-truth\ncorrelation","Consistency score"="Consistency\nscore","ICCoh"="ICCoh",
 "Performance under downsampling"="Downsampling\nGT correlation")
registry<-list();audit<-list();error_audit<-list();panels<-list()
view_order<-c("Combined","Real","Simulation")
row_positions<-function(n=N,h=H) {
 bottom<-1.15;top<-h-1.4
 bottom+(top-bottom)*(n+.6-seq_len(n))/(n+.2)
}
txt<-function(label,x,y,size=12,bold=FALSE,just="centre",col="black",rot=0) {
 grid.text(label,x=unit(x,"in"),y=unit(y,"in"),just=just,rot=rot,
  gp=gpar(fontfamily=font,fontsize=size,fontface=if(bold) "bold" else "plain",col=col))
}
box<-function(x,y,w,h,fill,col=NA,lwd=.5) grid.rect(x=unit(x,"in"),y=unit(y,"in"),width=unit(w,"in"),height=unit(h,"in"),gp=gpar(fill=fill,col=col,lwd=lwd))
heading<-function(title,x,width,view,h=H,fill="grey94") {
 box(x+width/2,h-.42,width,.33,fill,"grey30",.6)
 txt(title,x+width/2,h-.42,13,TRUE)
 txt(view,x+width/2,h-.73,10)
}
method_labels<-function(methods=order,h=H) {
 yy<-row_positions(length(methods),h)
 for(i in seq_along(methods)) txt(methods[[i]],.08,yy[[i]],14,TRUE,"left")
}
metric_data<-function(metric,view) {
 d<-summary[summary$metric==metric, ];d<-d[match(order,d$method), ]
 prefix<-switch(view,Combined="combined",Real="real",Simulation="simulation")
 d$value<-d[[paste0(prefix,"_raw_mean")]];d$se<-d[[paste0(prefix,"_raw_se")]]
 d$view<-view;d$hex<-unname(colors[d$method]);d$display_order<-seq_len(N)
 d$metric_label<-unname(title_names[metric]);d$plot_role<-if(metric %in% PRIMARY) "primary" else "secondary"
 d
}
build_panels<-function() {
for(view in active_view) for(metric in c(PRIMARY,CONSISTENCY,DOWN)) {
 if(view=="Real" && metric %in% c("Ground-truth correlation",DOWN)) next
 d<-metric_data(metric,view);d$method_factor<-factor(d$method,levels=rev(order))
 p<-ggplot(d,aes(x=method_factor,y=value,fill=method_factor))+
  geom_bar(data=d[is.finite(d$value), ],stat="identity",color="black",linewidth=.5)+
  geom_errorbar(data=d[is.finite(d$value)&is.finite(d$se), ],aes(ymin=value-se,ymax=value+se),width=.2,color="black",linewidth=.4)+
  scale_fill_manual(values=colors,drop=FALSE)+scale_x_discrete(limits=rev(order),drop=FALSE)+coord_flip()+
  theme_minimal(base_family=font)+theme(panel.grid=element_blank(),axis.text=element_blank(),axis.title=element_blank(),legend.position="none")
 if(anyNA(d$value)) p<-p+geom_text(data=d[is.na(d$value), ],aes(x=method_factor,y=0,label="NA"),inherit.aes=FALSE,size=3,family=font,hjust=0)
 if(any(d$value==0,na.rm=TRUE)) p<-p+geom_text(data=d[is.finite(d$value)&d$value==0, ],aes(x=method_factor,y=0,label="0"),inherit.aes=FALSE,size=3,family=font,hjust=0)
 build<-ggplot_build(p);g<-ggplotGrob(p);body<-g$grobs[[which(g$layout$name=="panel")]]
 range<-build$layout$panel_params[[1]]$x.range
 key<-paste(view,metric,sep="|");panels[[key]]<<-list(grob=body,range=range,data=d)
 el<-build$data[[2]]
 if(nrow(el)) error_audit[[length(error_audit)+1L]]<<-data.frame(view=view,metric=metric,method=order[N+1-as.integer(el$x)],lower=el$ymin,upper=el$ymax,cap_width=el$xmax-el$xmin)
 layer<-build$data[[1]]
 if(nrow(layer)) {
  audit[[length(audit)+1L]]<<-data.frame(view=view,metric=metric,method=order[N+1-as.integer(layer$x)],
   actual_mean=ifelse(layer$ymin<0,layer$ymin,layer$ymax),actual_factor_position=as.numeric(layer$x),actual_fill=layer$fill)
 }
}
}

draw_metric<-function(metric,view,x,h=H,title_override=NULL) {
 q<-panels[[paste(view,metric,sep="|")]]
 label<-if(is.null(title_override)) title_names[[metric]] else title_override
 txt(label,x+METRIC_W/2,h-1.12,12,TRUE)
 pushViewport(viewport(x=unit(x,"in"),y=unit(1.15,"in"),width=unit(METRIC_W,"in"),height=unit(h-2.55,"in"),just=c("left","bottom"),clip="on"))
 grid.draw(q$grob);popViewport()
 ticks<-pretty(q$range,n=3);ticks<-ticks[ticks>=q$range[[1]] & ticks<=q$range[[2]]]
 for(t in ticks) txt(format(t,trim=TRUE,digits=3),x+METRIC_W*(t-q$range[[1]])/diff(q$range),.99,10)
}
rank_cols<-circlize::colorRamp2(c(1,N),c("#fee0d2","#a50f15"))
draw_rank<-function(x,h=H) {
 yy<-row_positions(N,h);rowh<-(h-2.55)/(N+.2)
 txt("Accuracy\nrank",x+RANK_W/2,h-1.12,12,TRUE)
 for(i in seq_len(N)) {
  v<-rank$Accuracy_reversed_rank[[i]]
  if(is.finite(v)) {
   w<-(RANK_W-.23)*v/N;box(x+.18+w/2,yy[[i]],w,rowh*.9,rank_cols(v),"black",.5)
   txt(format(rank$Accuracy_rank[[i]],trim=TRUE),x+.1,yy[[i]],9)
  } else txt("NA",x+.12,yy[[i]],10,just="left")
 }
 txt(paste0(N+1," − rank"),x+RANK_W/2,.99,10)
}
footnote<-function(width,view,kind="metrics",h=H) {
 label<-if(kind=="sd") "Mean batch-run SD per metric. Three significant digits; missing values are blank." else if(view=="Combined")
  "Shared metrics: real/simulation 50:50. GT and downsampling: simulation only. Bars: raw mean ± SE." else
  paste(view,"datasets. Bars: raw mean ± SE.")
 wrapped<-paste(strwrap(label,width=max(24,floor(width*12))),collapse="\n")
 txt(wrapped,width/2,.54,8.5)
}
save_fig<-function(name,draw,width,height=H,view="Combined",nrows=N,show_methods=TRUE,plotting) {
 stem<-file.path(OUT,name)
 with_device<-function(open) {open();id<-dev.cur();on.exit(if(id %in% dev.list()) dev.off(id));grid.newpage();draw()}
 for(ext in c("pdf","svg")) {
  tmp<-tempfile(fileext=paste0(".",ext))
  if(ext=="pdf") with_device(function() cairo_pdf(tmp,width=width,height=height,family=font)) else
   with_device(function() svglite::svglite(tmp,width=width,height=height,system_fonts=list(sans=font)))
  b<-readBin(tmp,"raw",n=file.info(tmp)$size)
  if(ext=="pdf") stopifnot(identical(tail(b,6L),charToRaw("%%EOF\n")))
  if(ext=="svg") stopifnot(grepl("</svg>",rawToChar(tail(b,100))))
  writeBin(b,paste0(stem,".",ext));unlink(tmp)
 }
 tmp<-tempfile(fileext=".png")
 with_device(function() png(tmp,width=width,height=height,units="in",res=300,type="cairo-png",family=font))
 b<-png::writePNG(png::readPNG(tmp,native=TRUE),target=raw(),dpi=300);writeBin(b,paste0(stem,".png"));unlink(tmp)
 plotting$figure<-name
  if(!"plot_row" %in% names(plotting)) plotting$plot_row<-match(plotting$method,order)
  plotting$y_inches<-row_positions(nrows,height)[plotting$plot_row]
  plotting$PDF_y_center_points<-(height-plotting$y_inches)*72
  if("metric" %in% names(plotting) && "se" %in% names(plotting)) {
    mm<-unique(plotting$metric)
    x0<-if(name=="Accuracy_Primary_Secondary_Combined") start_primary else if(show_methods) LABEL_W else PAD
    xx<-x0+(match(plotting$metric,mm)-1)*STEP
    if(name=="Accuracy_Primary_Secondary_Combined") xx<-xx+ifelse(match(plotting$metric,mm)>4,GAP-COL_GAP,0)
    plotting$panel_left_inches<-xx;plotting$panel_width_inches<-METRIC_W
    plotting$scale_min<-vapply(plotting$metric,function(m) panels[[paste(view,m,sep="|")]]$range[[1]],numeric(1))
    plotting$scale_max<-vapply(plotting$metric,function(m) panels[[paste(view,m,sep="|")]]$range[[2]],numeric(1))
  }
  if("label" %in% names(plotting)) {
    x0<-if(show_methods) LABEL_W else PAD
    plotting$PDF_x_center_points<-(x0+(plotting$plot_column-.5)*SD_W)*72
  }
  write.csv(plotting,paste0(stem,"_plotting.csv"),row.names=FALSE,na="NA")
 registry[[length(registry)+1L]]<<-data.frame(figure=name,view=view,width_inches=width,height_inches=height,
  n_rows=nrows,show_methods=show_methods,plotting_csv=paste0(name,"_plotting.csv"))
}


# Only the explicitly requested A-C main figures are rendered.
cfg<-jsonlite::fromJSON(file.path(PROJECT,"config/analysis_version.json"))
nsd<-read.csv(file.path(PROJECT,"tables/batch_SD_normalized_method_summary.csv"),check.names=FALSE)
info_all<-read.csv(file.path(PROJECT,"tables/method_information_verified.csv"),check.names=FALSE)
VAR_W<-1.16
fill_bind<-function(frames) {
 cols<-unique(unlist(lapply(frames,names)))
 do.call(rbind,lapply(frames,function(d){for(c in setdiff(cols,names(d))) d[[c]]<-NA;d[,cols]}))
}
export_main<-function(name,draw,width,view,plotting) {
 stem<-file.path(OUT,name)
 with_device<-function(open) {open();id<-dev.cur();on.exit(if(id %in% dev.list()) dev.off(id));grid.newpage();draw()}
 for(ext in c("pdf","svg")) {
  tmp<-tempfile(fileext=paste0(".",ext))
  if(ext=="pdf") with_device(function() cairo_pdf(tmp,width=width,height=H,family=font)) else
   with_device(function() svglite::svglite(tmp,width=width,height=H,system_fonts=list(sans=font)))
  b<-readBin(tmp,"raw",n=file.info(tmp)$size)
  if(ext=="pdf") stopifnot(identical(tail(b,6L),charToRaw("%%EOF\n")))
  if(ext=="svg") stopifnot(grepl("</svg>",rawToChar(tail(b,100))))
  writeBin(b,paste0(stem,".",ext));unlink(tmp)
 }
 tmp<-tempfile(fileext=".png")
 with_device(function() png(tmp,width=width,height=H,units="in",res=300,type="cairo-png",family=font))
 writeBin(png::writePNG(png::readPNG(tmp,native=TRUE),target=raw(),dpi=300),paste0(stem,".png"));unlink(tmp)
 plotting$figure<-name;plotting$version<-cfg$version
 plotting$y_inches<-row_positions()[plotting$plot_row]
 plotting$PDF_y_center_points<-(H-plotting$y_inches)*72
 write.csv(plotting,paste0(stem,"_plotting.csv"),row.names=FALSE,na="NA")
 registry[[length(registry)+1L]]<<-data.frame(figure=name,view=view,width_inches=width,height_inches=H,n_rows=N,show_methods=TRUE,plotting_csv=paste0(name,"_plotting.csv"))
}
draw_methods_table<-function() {
 yy<-row_positions();rowh<-(H-2.55)/(N+.2)
 for(i in seq_len(N)) if(i%%2L==1L) box(A_X+A_WIDTH/2,yy[[i]],A_WIDTH,rowh*.98,"grey96",NA)
 box(A_X+A_WIDTH/2,H-.42,A_WIDTH,.33,"#808080",NA)
 txt("a.  Methods",A_X+A_WIDTH/2,H-.42,13,TRUE,col="white")
 req_x<-A_X+A_COL_W[["method"]]+A_COL_W[["platform"]]
 req_w<-sum(A_COL_W[c("dl","input","additional")])
 box(req_x+req_w/2,H-.73,req_w,.28,"grey92",NA)
 txt("Requirements",req_x+req_w/2,H-.73,10)
 starts<-A_X+c(0,cumsum(A_COL_W)[-length(A_COL_W)]);centers<-starts+A_COL_W/2
 labels<-c("RNA velocity\nmethod","Platform","DL?","Input","Additional input")
 for(j in seq_along(labels)) txt(labels[[j]],centers[[j]],H-1.12,9.5,TRUE)
 for(i in seq_len(N)) {
  txt(info$method[[i]],starts[[1]]+.04,yy[[i]],9,TRUE,"left")
  txt(info$Platform[[i]],centers[[2]],yy[[i]],8)
  txt(info[["DL?"]][[i]],centers[[3]],yy[[i]],7.2)
  txt(info$Input[[i]],centers[[4]],yy[[i]],7.2)
  txt(info[["Additional input"]][[i]],centers[[5]],yy[[i]],7.2)
 }
}
for(active_view in cfg$figure_views) {
 rank<-read.csv(file.path(PROJECT,paste0("tables/accuracy_scores_ranks_",active_view,".csv")),check.names=FALSE)
 order<-rank$method
 stopifnot(length(order)==N)
 info<-info_all[match(order,info_all$method),];stopifnot(identical(info$method,order))
 panels<-list();build_panels()
 pm<-if(active_view=="Real") PRIMARY[PRIMARY!="Ground-truth correlation"] else PRIMARY
 sm<-if(active_view=="Real") CONSISTENCY else c(CONSISTENCY,DOWN)
 A_X<-.12;A_COL_W<-c(method=1.78,platform=.78,dl=.72,input=.82,additional=1.42)
 A_WIDTH<-sum(A_COL_W);B_X<-A_X+A_WIDTH+GAP;B_RANK_X<-B_X
 B_PRIMARY_X<-B_RANK_X+RANK_W+GAP
 B_WIDTH<-RANK_W+GAP+block_span(length(pm));C_X<-B_X+B_WIDTH+GAP
 C_CONS_X<-C_X;C_VAR_X<-C_CONS_X+block_span(length(CONSISTENCY))+GAP
 C_DS_X<-C_VAR_X+VAR_W+.08
 C_WIDTH<-block_span(length(CONSISTENCY))+GAP+VAR_W+
  if(active_view=="Real") 0 else .08+METRIC_W
 AC_WIDTH<-C_X+C_WIDTH+PAD
 mm<-c(pm,sm)
 xx<-c(B_PRIMARY_X+(seq_along(pm)-1)*STEP,
       C_CONS_X+(seq_along(CONSISTENCY)-1)*STEP,
       if(active_view=="Real") numeric(0) else C_DS_X)
 frames<-lapply(seq_along(mm),function(j) {
  m<-mm[[j]];d<-metric_data(m,active_view);d$plot_row<-seq_len(N)
  d$panel_left_inches<-xx[[j]];d$panel_width_inches<-METRIC_W
  d$scale_min<-panels[[paste(active_view,m,sep="|")]]$range[[1]]
  d$scale_max<-panels[[paste(active_view,m,sep="|")]]$range[[2]]
  d
 })
 batch<-nsd[match(order,nsd$method),]
 batch$value<-batch[[switch(active_view,Combined="combined_score",Real="real_score",Simulation="simulation_score")]]
 batch$label<-ifelse(is.finite(batch$value),ifelse(batch$value==0,"0",sprintf("%.3g",batch$value)),"")
 batch$plot_role<-"normalized_SD";batch$metric<-"Standardized batch variability";batch$view<-active_view
 batch$plot_row<-seq_len(N);batch$PDF_x_center_points<-(C_VAR_X+VAR_W/2)*72
 rr<-rank;rr$value<-rr$Accuracy_reversed_rank;rr$label<-as.character(rr$Accuracy_rank)
 rr$plot_role<-"rank_display";rr$plot_row<-seq_len(N)
 rr$PDF_x_label_points<-(B_RANK_X+.1)*72
 rr$rank_panel_left_inches<-B_RANK_X;rr$rank_panel_width_inches<-RANK_W
 plotting<-fill_bind(c(list(rr),frames,list(batch)))
 name<-paste0("Accuracy_Methods_Primary_Secondary_AC_",active_view)
 export_main(name,function() {
  draw_methods_table()
  box(B_X+B_WIDTH/2,H-.42,B_WIDTH,.33,"#B75A5E",NA)
  txt("b.  Primary scientific metrics",B_X+B_WIDTH/2,H-.42,13,TRUE,col="white")
  box(B_PRIMARY_X+block_span(length(pm))/2,H-.73,block_span(length(pm)),.28,"#E6C1C3",NA)
  txt(paste0("Directional accuracy — ",active_view),B_PRIMARY_X+block_span(length(pm))/2,H-.73,11,TRUE)
  box(C_X+C_WIDTH/2,H-.42,C_WIDTH,.33,"#5D9EA3",NA)
  txt("c.  Secondary scientific metrics",C_X+C_WIDTH/2,H-.42,13,TRUE,col="white")
  cw<-block_span(length(CONSISTENCY))
  box(C_CONS_X+cw/2,H-.73,cw,.28,"#C9D8D8",NA);txt("Consistency",C_CONS_X+cw/2,H-.73,11,TRUE)
  sw<-C_X+C_WIDTH-C_VAR_X
  box(C_VAR_X+sw/2,H-.73,sw,.28,"#B8A6CC",NA);txt("Stability",C_VAR_X+sw/2,H-.73,11,TRUE)
  draw_rank(B_RANK_X)
  primary_titles<-c("Velocity\nangle","CBDir","Transition\nscore","Ground-truth\ncorrelation")
  for(j in seq_along(pm)) draw_metric(pm[[j]],active_view,B_PRIMARY_X+(j-1)*STEP,title_override=primary_titles[[j]])
  for(j in seq_along(CONSISTENCY)) draw_metric(CONSISTENCY[[j]],active_view,C_CONS_X+(j-1)*STEP)
  txt("Batch-run\nrelative SD",C_VAR_X+VAR_W/2,H-1.12,10.5,TRUE)
  yy<-row_positions()
  for(i in seq_len(N)) txt(if(nzchar(batch$label[[i]])) batch$label[[i]] else "NA",C_VAR_X+VAR_W/2,yy[[i]],9)
  if(active_view!="Real") draw_metric(DOWN,active_view,C_DS_X,title_override="DS")
  txt(paste0(active_view," Accuracy ranks; bar length = ",N+1," − rank. Metric bars: raw means ± dataset SE."),AC_WIDTH/2,.62,8.5)
  txt(if(active_view=="Combined")
   "Shared metrics real/simulation 50:50; GT/DS simulation only. Batch-run: lower = less relative variability; not raw SD."
   else if(active_view=="Real")
   "Real data only; GT and DS are not constructed. Batch-run: lower = less relative variability; not raw SD."
   else "Simulation data only. Batch-run: lower = less relative variability; not raw SD. DS: downsampling GT correlation.",
   AC_WIDTH/2,.38,8.5)
 },AC_WIDTH,active_view,plotting)
 a<-info;a$figure<-name;a$view<-active_view;a$plot_row<-seq_len(N);a$PDF_y_center_points<-(H-row_positions())*72
 b<-fill_bind(c(list(rr),frames[seq_along(pm)]))
 c<-fill_bind(c(frames[length(pm)+seq_along(CONSISTENCY)],list(batch),
               if(active_view=="Real") list() else list(frames[[length(frames)]])))
 for(panel in c("A","B","C")) {
  d<-switch(panel,A=a,B=b,C=c);d$figure<-name;d$PDF_y_center_points<-(H-row_positions()[d$plot_row])*72
  write.csv(d,file.path(OUT,paste0(name,"_panel_",panel,"_plotting.csv")),row.names=FALSE,na="NA")
 }
 layout<-data.frame(method=order,view=active_view,plot_row=seq_len(N),y_inches=row_positions(),PDF_y_center_points=(H-row_positions())*72)
 write.csv(layout,file.path(PROJECT,paste0("tables/row_layout_",active_view,".csv")),row.names=FALSE)
}
write.csv(do.call(rbind,registry),file.path(PROJECT,"figure_index.csv"),row.names=FALSE)
write.csv(do.call(rbind,audit),file.path(PROJECT,"tables/actual_ggplot_bar_layers.csv"),row.names=FALSE)
write.csv(do.call(rbind,error_audit),file.path(PROJECT,"tables/actual_ggplot_errorbar_layers.csv"),row.names=FALSE)
writeLines(font,file.path(PROJECT,"logs/font_family.txt"))
capture.output(sessionInfo(),file=file.path(PROJECT,"logs/R_sessionInfo.txt"))
ip<-as.data.frame(installed.packages());write.csv(ip[,c("Package","Version","Built")],file.path(PROJECT,"logs/R_installed_packages.csv"),row.names=FALSE)
if(layout_id %in% dev.list()) dev.off(layout_id);unlink(layout_file)
message("Rendered ",length(registry)," requested type-specific A-C main figures.")
