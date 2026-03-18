function search_difficulty(resfile,stimdur_t,numblock_max,tms_condition)

%% Effect of task difficulty on the frequency of the attentional sampling.

%%% INPUT
% resfile: log file (e.g. 'test.log')
% setsizes: total number of stimuli (adapted for 4 elements)
% stimdur: individual SOA
% tms_condition: TMS coil (1), Sham coil (2), noTMS (3)

%%% CONDITIONS
% thetask = 1: L vs +
% thetask = 2: L vs T
% thetask = 3: Ld vs T

%%% TRIGGERS
% Beginning of the trial, trial type
% thetask = 1: outlpt1(1);WaitSecs(0.001);outlpt1(0);
% thetask = 2: outlpt1(1);WaitSecs(0.001);outlpt1(0);
% thetask = 3: outlpt1(1);WaitSecs(0.001);outlpt1(0);

% Mask onset: outlpt1(100);WaitSecs(0.001);outlpt1(0);
% End of the trial: outlpt1(101);WaitSecs(0.001);outlpt1(0);

% Answer
% Correct: outlpt1(22);WaitSecs(0.001);outlpt1(0);
% Incorrect: outlpt1(24);WaitSecs(0.001);outlpt1(0);

%% Task
setsizes = 4;

PsychJavaTrouble
debug=0 ;
Screen('Preference','SkipSyncTests', 1);echo off
if debug, screenrect = [0 0 600 400]; else screenrect=[]; end

framerate=140; ScreenRes=[800 600]; %in pixels 640 480
if debug, ScreenRes = [400 300]; end
%%%% File Data %%%%
if exist (resfile)==2
    visualsearchnoiseLT = fopen(resfile,'a');
else
    visualsearchnoiseLT = fopen(resfile,'w');
    fprintf('trial\tRT\tsetsize\tangletarget\ttargetpresent\tcorrect\tcorrect\tthetask\tstimdur\tanglesL\n');
end;

%%%% Negativ feedback %%%%
feedback=1;
incorrectbeepsound=0.8*sin(0:0.15:250)';

%%%% Open window %%%%
whichScreen = max(Screen('Screens'));
pixelSizes=Screen('PixelSizes',whichScreen);
if max(pixelSizes)<16, fprintf('Sorry, I need a screen that supports 16- or 32-bit pixelSize.\n'); return; end
HideCursor;
black = BlackIndex(whichScreen); white = WhiteIndex(whichScreen); gray = (black + white) / 2; if round(gray)==white, gray=black;end

backgroundcolor=gray;

[window,screenrect] = Screen('OpenWindow', whichScreen,backgroundcolor,screenrect,max(pixelSizes));
Screen(window,'BlendFunction',GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
Screen('TextSize',window,20);
screens=Screen('Screens');
screenNumber=max(screens);

%%%% Sanity checks %%%%
hz=Screen('NominalFrameRate',window);
if hz~=framerate, disp('The declared Framerate does not match the current settings'); Screen('CloseAll'); return; end
if (ScreenRes(1)~=screenrect(3)) || (ScreenRes(2)~=screenrect(4)), disp('The declared Screen Resolution does not match the current settings'); Screen('CloseAll'); return; end

[xcenter,ycenter]=RectCenter(screenrect);
white=WhiteIndex(screenNumber);
black=BlackIndex(screenNumber);
gray=(white+black)/2;
if round(gray)==white
    gray=black;
end

%%%% Display %%%%
KEYESC=KbName('esc');
thekey = KbName('alt');
keyblock = KbName('left_control');

stimSize = 40;
boxsize=[-1 -1 1 1]*stimSize/2;

nTrials = 1584;
x = 18;%(setsizes*2)-1;
thetask = 2;

block_size = 72;

towait = 1:0.1:2;

%%%% Possible positions %%%%
nbpts = 18;%(setsizes*2)+2;
r =180;

possiblepositions = 1 : nbpts;
POSSXG = xcenter + sin(linspace(pi/(setsizes*2),((x/(setsizes*2))*pi),nbpts))*r;   %A changer pour changer la setsize
POSSYG = ycenter + cos(linspace(pi/(setsizes*2),((x/(setsizes*2))*pi),nbpts))*r;  %A changer pour changer la setsize

%%%% Stimuli %%%%
stimL = ones(9,9,3)*gray;
stimL(:,1,1) = 255;
stimL(9,:,1) = 255;
stimL(:,1,2) = 0;
stimL(9,:,2) = 0;
stimL(:,1,3) = 0;
stimL(9,:,3) = 0;
stimL = uint8(stimL);
stimL = imresize(stimL, [stimSize stimSize],'nearest');

stimT = ones(9,9,3)*gray;
stimT(1,:,1) = 255;
stimT(:,5,1) = 255;
stimT(1,:,2) = 0;
stimT(:,5,2) = 0;
stimT(1,:,3) = 0;
stimT(:,5,3) = 0;
stimT = uint8(stimT);
stimT = imresize(stimT, [stimSize stimSize],'nearest');

stimplus = ones(9,9,3)*gray;
stimplus(5,:,1) = 255;
stimplus(:,5,1) = 255;
stimplus(5,:,2) = 0;
stimplus(:,5,2) = 0;
stimplus(5,:,3) = 0;
stimplus(:,5,3) = 0;
stimplus = uint8(stimplus);
stimplus = imresize(stimplus, [stimSize stimSize],'nearest');

stimLd = ones(9,9,3)*gray;
stimLd(:,1,1) = 255;
stimLd(7,:,1) = 255;
stimLd(:,1,2) = 0;
stimLd(7,:,2) = 0;
stimLd(:,1,3) = 0;
stimLd(7,:,3) = 0;
stimLd = uint8(stimLd);
stimLd = imresize(stimLd, [stimSize stimSize],'nearest');

stimM = ones(9,9,3)*gray;
stimM([1 5 9],:,1) = 255;
stimM(:,[1 5 9],1) = 255;
stimM([1 5 9],:,2) = 0;
stimM(:,[1 5 9],2) = 0;
stimM([1 5 9],:,3) = 0;
stimM(:,[1 5 9],3) = 0;
stimM = uint8(stimM);
stimM = imresize(stimM, [stimSize stimSize],'nearest');

%%%% Circle %%%%
[x,y]=meshgrid(-100:100,-100:100);
alpha=1*exp(-((x/100).^2)-((y/100).^2));
noise = randSample(-127:128, round(size(alpha)/16));
noise = imresize(noise, size(alpha));
noise = 127+round(alpha.*noise);
noise = repmat(noise, [1 1 3]);
texNoise = Screen('MakeTexture', window, noise);

%%%% Conditions %%%%
nconditions = length(setsizes)*2*9; % tpresent *theangle *thedelays
nrepeats = ceil(nTrials/nconditions);

if nrepeats*nconditions ~= nTrials
    fprintf('Requested number of trials is not a multiple of the number of conditions, changing to %d\n',nconditions*nrepeats);
end;
counter = 0;

for r= 1:nrepeats
    for tpresent = 0:1
        for delays = 0.05:0.05:0.45
            counter = counter+1
            targetmat(counter) = tpresent;
            delaysmat(counter) = delays;
        end
    end;
end;

order = randperm(counter);
randtarget = targetmat(order);
randdelays = delaysmat(order);

count_block = 0;
block_number = 1;

for iTrial=1:nconditions*nrepeats,
    
    if count_block == block_size
        count_block = 0;
    end;
    
    count_block = count_block + 1;
    out = 1;
    if count_block == 1
        Screen('FillRect',window, backgroundcolor);
        
%         if block_number > 1
%             [~, ~, ~, ~, ~, perf, perftask, ~, ~,~,~,~] = textread(resfile,'%d\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\r');%
%             perfsub = (sum(perf(find(perftask == thetask)))/length (find(perftask == thetask)))*100;
%             
%             Screen ('DrawText', window, ['On the previous task your performance is: ' num2str(perfsub) '%'], xcenter-100, ycenter-150, [0 0 255]);
%         end;
        
        name = 'L vs. T';
        stimdur = stimdur_t;
        
        tms_cond = tms_condition(block_number);
        
        Screen ('DrawText', window, ['You will start block number ' num2str(block_number) '/' num2str(numblock_max)], xcenter-300, ycenter-100, [0 0 255]);
        Screen('Flip',window,0,1);
        
        while out
            [~, secs, keyCode] = KbCheck;
            outkey = Kbname('left_control');
            if keyCode(outkey)
                out = 0;
            end;
        end;
            
        block_number = block_number + 1;
        
    end;
    
    target = randtarget(iTrial);
    setsize = setsizes;
    delay_tms = randdelays(iTrial);
    
    %%% Define the task
    target_present = stimT;
    dist = stimL;
    
    Screen('FillRect',window, backgroundcolor);
    Screen ('FillOval', window, [0 0 255], [xcenter-5 ycenter-5 xcenter+5 ycenter+5]);
    Screen('Flip',window,0,1);
    GetChar(thekey);
    WaitSecs(randsample(towait,1));
    
    coordL=zeros(4,setsize);
    coordT=zeros(4,setsize);
    positions = [9 11 13 15];
    mypositions = randsample(positions,length(positions));

    %%%% Target and Possible Positions %%%%
    if target==1
        setsizeT=1;
        setsizeL=setsize-1;
        mypositionsT = mypositions(1);
        mypositionsL = mypositions(2:setsize);
    else
        setsizeT=0;
        setsizeL=setsize;
        mypositionsL = mypositions(1:setsize);
    end;
    
    %%%% Coordinates letters %%%%
    for g = 1:setsizeL
        coordL(:,g)= boxsize + [POSSXG(possiblepositions(mypositionsL(g))) POSSYG(possiblepositions(mypositionsL(g))) POSSXG(possiblepositions(mypositionsL(g))) POSSYG(possiblepositions(mypositionsL(g)))];
    end;
    
    for t = 1:setsizeT
        coordT(:,t)= boxsize + [POSSXG(possiblepositions(mypositionsT(t))) POSSYG(possiblepositions(mypositionsT(t))) POSSXG(possiblepositions(mypositionsT(t))) POSSYG(possiblepositions(mypositionsT(t)))];
    end;
    
    %%%% Textures of T, L and plus %%%%
    thedist = Screen('MakeTexture', window, dist);
    thetarget_present = Screen('MakeTexture', window, target_present);
    M = Screen('MakeTexture', window, stimM);
    
    %%%% Angle randomisation %%%%
%     thetheorder = [];%zeros(1,setsizes*nrepeats);
%     for a = 1:setsizes
%         theorder = randperm(counter);
%         thetheorder = ([thetheorder,theorder]);
%     end
%     
%     therandangleL = anglemat(thetheorder);
%     randangleL = reshape(therandangleL,[nconditions*nrepeats,setsizes]);
%     randangleT = anglemat(order);
    
    %%%% Angle randomisation %%%%
    anglepossible = [0 90 180 270];
    anglesL = [];
    angleT = randsample(anglepossible,1);
    for g = 1:setsize
        anglesL = [anglesL randsample(anglepossible,1)];
    end;
    
    %%%%%%%% Experimental loop %%%%%%%%
    correct = [0 1];
    theangleT = [0 1 90 180 270];
    
    for ssize = 1:setsizeL
        %         angleL = randangleL(iTrial,ssize);
        angleL = anglesL(ssize);
        Screen ('DrawTexture', window, thedist, [],coordL(:,ssize),angleL);
    end;
    
%     angleT = randangleT (iTrial);
    for ssizeT = 1:setsizeT
        Screen ('DrawTexture', window, thetarget_present, [],coordT(:,ssizeT),angleT);
    end;
    Screen ('FillOval', window, [0 0 255], [xcenter-5 ycenter-5 xcenter+5 ycenter+5]);
    Screen('Flip', window);
    
    TheStart = GetSecs;
    
    outlpt1(100);WaitSecs(0.001);outlpt1(0); % Stimulus onset
    
    %draw mask
    for ssize = 1:setsizeL
%         angleL = randangleL(iTrial,ssize);
        Screen ('DrawTexture', window, M, [],coordL(:,ssize),angleL);
    end;
    
    for ssizeT = 1:setsizeT
        Screen ('DrawTexture', window, M, [],coordT(:,ssizeT),angleT);
    end;
    Screen ('FillOval', window, [0 0 255], [xcenter-5 ycenter-5 xcenter+5 ycenter+5]);
    
    thecounter = 0;
    counter_tms1 = 0;
    counter_tms2 = 0;
    while GetSecs-TheStart < 0.5;
        if GetSecs-TheStart < stimdur
            
        end
        if counter_tms1 == 0 && GetSecs-TheStart >= delay_tms
            if tms_cond == 1 || tms_cond == 2
                outlpt1(1);WaitSecs(0.001);outlpt1(0); %Pulse 1
            end;
            pulse1time = GetSecs-TheStart;
            counter_tms1 = counter_tms1 + 1;
        end;
        if counter_tms1 == 1 && counter_tms2 == 0 && GetSecs-TheStart >= (delay_tms+0.026)
            if tms_cond == 1 || tms_cond == 2
                outlpt1(3);WaitSecs(0.001);outlpt1(0); %Pulse 2
            end;
            pulse2time = GetSecs-TheStart;
            counter_tms2 = counter_tms2 + 1;
        end
        if thecounter == 0 && GetSecs-TheStart >= stimdur
            Screen('Flip', window);
            outlpt1(102);WaitSecs(0.001);outlpt1(0); % Mask onset
            thecounter = thecounter + 1;
        end
    end;
    
    Screen('FillRect', window, gray, screenrect);
    Screen ('FillOval', window, [0 0 255], [xcenter-5 ycenter-5 xcenter+5 ycenter+5]);
    Screen('Flip', window);
    
    outlpt1(104);WaitSecs(0.001);outlpt1(0);
    
    [~, secs, keyCode] = KbCheck;
    keyPressed=find(keyCode);
    
    if ismember(KEYESC,keyPressed),
        Screen('CloseAll');
        fclose all;
        break
    end
    
    resp = 1;
    while resp
        
        [~, secs, keyCode] = KbCheck;
        yesKey = KbName('left');
        noKey= KbName('right');
        
        if ismember(KEYESC,keyPressed),
            Screen('CloseAll');
            fclose all;
            break
        end
        
        if keyCode(yesKey) || keyCode(noKey)
            if keyCode(yesKey)
                if target
                    correct = 1;
                    outlpt1(22);WaitSecs(0.001);outlpt1(0);
                else
                    correct = 0;
                    outlpt1(24);WaitSecs(0.001);outlpt1(0);
                end;
            end;
            if keyCode(noKey)
                if target
                    correct = 0;
                    outlpt1(24);WaitSecs(0.001);outlpt1(0);
                else
                    correct = 1;
                    outlpt1(22);WaitSecs(0.001);outlpt1(0);
                end;
            end;
            resp = 0;
        end;
    end;
    RT=secs-TheStart;
    %%%%%%%% End of the Experimental loop %%%%%%%%
    
    if target
        theangleT = angleT;
    else
        theangleT = 1;
    end;
    
    if keyCode(yesKey)
        if target
        else
            if feedback ==1; try sound (incorrectbeepsound);  catch; end;end;
        end;
    end;
    
    if keyCode(noKey)
        if target
            if feedback ==1; try sound (incorrectbeepsound); catch; end;end
        else
        end;
    end;
    
    if keyCode==0
        if target==1
            if feedback == 1; try sound(incorrectbeepsound); catch; end; end;
        else
        end;
    end;
    
    %%% Attention : a adapter a la taille de la setsize
    fprintf(visualsearchnoiseLT,'%d\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\r',iTrial,RT,setsize,theangleT,target,correct,thetask,tms_cond,stimdur,delay_tms,pulse1time,pulse2time,anglesL(1:4))
    
end;

Priority(0);
%%% Attention : a adapter a la taille de la setsize
fprintf(visualsearchnoiseLT,'%d\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\r',iTrial,RT,setsize,theangleT,target,correct,thetask,tms_cond,stimdur,delay_tms,pulse1time,pulse2time,anglesL(1:4))
fclose(visualsearchnoiseLT);

ShowCursor
Screen('CloseAll');
end